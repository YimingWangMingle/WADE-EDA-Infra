import argparse
import random
from pathlib import Path

import numpy as np
import torch

from kreda.rl.config import load_store
from kreda.rl.io import file_hash, publication, verify_publication, write_json, write_jsonl
from kreda.rl.learning import FrozenEvidenceModel
from kreda.rl.release_feedback import read_json, run_expert

from .blind import LLM_SEEDS, profile_for
from .sessions import LLM, module, rollout
from .supervision import collect, fit

GRPO = module("grpo/grpo.py")
POLICIES = ("wade", "execution", "qwen-9b", "qwen-4b", "qwen-0.8b", "gemma-4b", "deepanalyze-8b")
TRAINED = POLICIES[:2]


def snapshot(path, policy):
    if (path / "adapter_config.json").exists():
        raise ValueError("expected original base model")
    files = {
        f.name: file_hash(f)
        for f in sorted(path.iterdir())
        if f.is_file() and f.suffix in (".safetensors", ".json", ".jinja", ".model", ".bin")
    }
    if policy in (*TRAINED, "qwen-9b"):
        for line in (LLM / "evaluation/final50/base.sha256").read_text().splitlines():
            expected, name = line.split()
            if files.get(name) != expected:
                raise ValueError(f"Qwen3.5-9B base mismatch: {name}")
    if not any(k.endswith((".safetensors", ".bin")) for k in files):
        raise ValueError("model weights missing")
    return files


class Actor:
    def __init__(self, path, policy, device):
        from transformers import AutoTokenizer

        if device.startswith("npu"):
            __import__("torch_npu")
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        self.policy, self.device = policy, device
        self.base = snapshot(path, policy)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if policy == "gemma-4b":
            from transformers import Gemma3ForConditionalGeneration as Model
        else:
            from transformers import Qwen3_5ForConditionalGeneration as Model
        self.net = (
            Model.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
            )
            .to(device)
            .eval()
        )
        eos = self.net.generation_config.eos_token_id
        self.ends = set(eos if isinstance(eos, list) else [eos]) | {self.tokenizer.eos_token_id}
        if policy in TRAINED:
            from peft import LoraConfig, get_peft_model

            targets = [
                n
                for n, _ in self.net.named_modules()
                if ".language_model." in n
                and n.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
            ]
            self.adapter = get_peft_model(
                self.net,
                LoraConfig(
                    r=4, lora_alpha=8, target_modules=targets, bias="none", lora_dropout=0.0
                ),
            )
            self.net.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.params = {k: v for k, v in self.adapter.named_parameters() if v.requires_grad}
            if sum(p.numel() for p in self.params.values()) != 557056:
                raise ValueError("wrong adapter size")
            self.opt = torch.optim.AdamW(
                self.params.values(), lr=1e-5, weight_decay=0.0, foreach=False
            )
            self.adapter.eval()
        self.rng = random.Random(42)

    @torch.no_grad()
    def sample(self, messages, seed, *, items=None, generator=None):
        tok = self.tokenizer
        if self.policy == "gemma-4b":
            messages = [{"role": "user", "content": "\n".join(m["content"] for m in messages)}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok.encode(text, add_special_tokens=False)
        if not 0 < len(ids) < 4096:
            raise ValueError("prompt outside registered budget")
        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
        generated, old = [], []
        for _ in range(min(64, 4096 - len(ids))):
            if self.policy == "gemma-4b":
                x = torch.tensor([ids + generated], device=self.device)
                logits = self.net(input_ids=x, use_cache=False, return_dict=True).logits[0, -1]
                lp = (logits.float() / 0.7).log_softmax(-1)
            else:
                lp = GRPO.distribution(self.net, ids + generated, self.device)
            token = torch.multinomial(lp.exp().cpu(), 1, generator=generator).item()
            generated.append(token)
            old.append(lp[token].item())
            if token in self.ends:
                break
        if items is not None:
            items.append((ids, generated, old))
        return tok.decode(generated, skip_special_tokens=True)

    def save(self, out, profile, groups, feedback, parent):
        with publication(out) as dest:
            torch.save(
                {
                    "weights": {n: p.detach().cpu() for n, p in self.params.items()},
                    "optimizer": self.opt.state_dict(),
                    "shuffle": self.rng.getstate(),
                },
                dest / "state.pt",
            )
            write_json(
                dest / "policy.json",
                {
                    "policy": self.policy,
                    "base": self.base,
                    "groups": groups,
                    "dataset": profile["dataset_id"],
                    "context": profile["context"],
                    "feedback": feedback,
                    "parent": parent,
                },
            )

    def restore(self, folder, profile, groups):
        verify_publication(folder)
        meta = read_json(folder / "policy.json")
        if (meta["dataset"], meta["context"], meta["base"], meta["policy"], meta["groups"]) != (
            profile["dataset_id"],
            profile["context"],
            self.base,
            self.policy,
            groups,
        ):
            raise ValueError("policy, dataset, base or training stage mismatch")
        state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(state["weights"][name])
        self.opt.load_state_dict(state["optimizer"])
        self.rng.setstate(state["shuffle"])
        return file_hash(folder / "files.json")


def feedback_for(folder, profile, source):
    fit_path = folder / "fit"
    verify_publication(fit_path)
    verify_publication(folder / "materials")
    receipt = read_json(fit_path / "receipt.json")
    binding = read_json(folder / "materials/manifest.json")["binding"]
    if (
        binding["source"] != source
        or binding["dataset"] != profile["dataset_id"]
        or binding["context"] != profile["context"]
        or binding["stage"] != folder.name
        or receipt["judge_sha256"] != file_hash(folder / "materials/files.json")
    ):
        raise ValueError("feedback source mismatch")
    reward = FrozenEvidenceModel.load(fit_path / "reward")
    potential = FrozenEvidenceModel.load(fit_path / "potential", reward_path=fit_path / "reward")
    for m in (reward, potential):
        if m.metadata["dataset_id"] != profile["dataset_id"] or m.artifact_hash != receipt[m.kind]:
            raise ValueError("feedback changed")
    return reward, potential


def train(actor, store, profile, root, stage, source):
    feedback = feedback_for(root / stage, profile, source) if actor.policy == "wade" else None
    start = 0 if stage == "initial" else 16
    for g in range(start, start + 16):
        items, rewards = [], []
        for branch in range(4):
            seed = 54001 + 4 * g + branch
            gen = torch.Generator(device="cpu").manual_seed(seed)

            def decide(messages, sampler, items=items, gen=gen):
                return actor.sample(messages, sampler, items=items, generator=gen)

            _, _, values = rollout(
                store,
                profile,
                decide,
                54001 + 4 * g,
                actor.policy,
                split="train",
                feedback=feedback,
            )
            rewards.append(values)
        vals = np.asarray(GRPO.advantages(rewards)).ravel().tolist()
        if len(items) != len(vals) or len(vals) != 80:
            raise ValueError("incomplete group")
        for item in items:
            GRPO.backward(actor.net, item, 0.0, actor.device, check=True)
        order = list(range(80))
        actor.rng.shuffle(order)
        for j in range(0, 80, 4):
            batch = order[j : j + 4]
            if not any(vals[i] for i in batch):
                continue
            actor.opt.zero_grad(set_to_none=True)
            for i in batch:
                if vals[i]:
                    GRPO.backward(actor.net, items[i], vals[i], actor.device)
            torch.nn.utils.clip_grad_norm_(
                list(actor.params.values()), 1.0, foreach=False, error_if_nonfinite=True
            )
            actor.opt.step()
        actor.opt.zero_grad(set_to_none=True)
        print(actor.policy, g + 1, flush=True)
    actor.save(
        root / actor.policy / stage,
        profile,
        start + 16,
        [m.artifact_hash for m in feedback] if feedback else None,
        source,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["collect", "label", "fit", "train", "evaluate"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=["initial", "refresh"])
    parser.add_argument("--policy", choices=POLICIES, default="wade")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-url")
    parser.add_argument("--max-calls", type=int)
    args = parser.parse_args()
    phase, stage, root, policy = args.phase, args.stage, args.root, args.policy
    if (phase == "evaluate") == bool(stage):
        parser.error("use --stage for all phases except evaluate")
    if (
        phase in ("collect", "label", "fit")
        and policy != "wade"
        or phase == "train"
        and policy not in TRAINED
    ):
        parser.error("only WADE collects labels, only WADE and execution update policies")
    if phase not in ("label", "fit") and not args.model and policy != "deepanalyze-8b":
        parser.error("--model must point to a local original model")
    profile = profile_for(args.dataset)
    if profile["name"] != "hvfhv":
        parser.error("expected hvfhv")
    root.mkdir(exist_ok=True, parents=True)
    marker = root / "llm-dataset.json"
    binding = {"data": file_hash(args.dataset / "files.json")}
    if not marker.exists() and not any(root.iterdir()):
        write_json(marker, binding)
    if not marker.exists() or read_json(marker) != binding:
        parser.error("use a separate output directory per experiment")
    if phase in ("label", "fit"):
        folder = root / stage
        verify_publication(folder / "materials")
        if phase == "fit":
            return fit(folder)
        if not args.base_url or not args.max_calls:
            parser.error("label requires --base-url and --max-calls")
        return run_expert(folder / "materials", folder / "expert", args.base_url, args.max_calls)
    config = "wade.yaml" if policy == "wade" else "config.yaml"
    _, store, db, _ = load_store(args.dataset / config)
    if db != profile["dataset_id"]:
        raise ValueError("dataset mismatch")
    if policy == "deepanalyze-8b":
        from .native import evaluate

        return evaluate(root, args.dataset.resolve(), profile, LLM_SEEDS)
    actor = Actor(args.model, policy, args.device)
    source = actor.base
    if policy in TRAINED and (phase == "evaluate" or stage == "refresh"):
        previous, groups = ("refresh", 32) if phase == "evaluate" else ("initial", 16)
        source = actor.restore(root / policy / previous, profile, groups)
    if phase == "collect":
        return collect(root, stage, store, profile, actor.sample, source)
    if phase == "train":
        return train(actor, store, profile, root, stage, source)
    with publication(root / "evaluation" / policy) as out:
        write_json(
            out / "policy.json",
            {"policy": policy, "source": source, "base": actor.base, "dataset": db},
        )
        write_jsonl(
            out / "traces.jsonl",
            (rollout(store, profile, actor.sample, s, policy)[0] for s in LLM_SEEDS),
        )


if __name__ == "__main__":
    main()
