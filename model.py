from typing import Optional

import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Model, PreTrainedModel

from config import (
    EOS_TOKEN,
    GROUP_SIZE,
    MAX_THUMB_LENGTH,
    PAD_TOKEN,
    SEPARATOR_TOKEN,
    SKETCH_FACTOR,
    TIME_SIGNATURE_CLASSES,
    VOCAB_SIZE,
    model_configs,
)


class SketchDecoder(PreTrainedModel):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.sketch_embedding = torch.nn.Linear(GROUP_SIZE * VOCAB_SIZE, config.n_embd)
        self.thumb_length_embedding = torch.nn.Embedding(MAX_THUMB_LENGTH, config.n_embd)
        self.time_signature_embedding = torch.nn.Embedding(TIME_SIGNATURE_CLASSES, config.n_embd)
        torch.nn.init.normal_(self.sketch_embedding.weight, std=0.02)
        self.base = GPT2Model(config)

    def forward(self, groups, time_signature, thumb_len):
        prefix = torch.cat(
            (self.thumb_length_embedding(thumb_len), self.time_signature_embedding(time_signature)),
            dim=1,
        )
        if groups.shape[1]:
            one_hot = F.one_hot(groups, num_classes=VOCAB_SIZE).reshape(
                groups.shape[0], groups.shape[1], GROUP_SIZE * VOCAB_SIZE
            )
            prefix = torch.cat((prefix, self.sketch_embedding(one_hot.float())), dim=1)
        return self.base(inputs_embeds=prefix, use_cache=False).last_hidden_state


class RefinementDecoder(PreTrainedModel):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.base = GPT2LMHeadModel(config)

    def forward(self, encoded_groups, targets):
        features = encoded_groups.reshape(-1, self.config.n_embd)
        targets = targets.reshape(-1, GROUP_SIZE)
        embeddings = self.base.transformer.wte(targets)
        inputs = torch.cat((features[:, None], embeddings), dim=1)
        labels = torch.cat((torch.ones_like(targets[:, :1]), targets), dim=1)
        labels[labels == PAD_TOKEN] = -100
        return self.base(inputs_embeds=inputs, labels=labels, use_cache=False)

    @torch.no_grad()
    def generate(self, features, temperature: float, top_k: int):
        inputs = features
        output = []
        for _ in range(GROUP_SIZE):
            logits = self.base(inputs_embeds=inputs, use_cache=False).logits[:, -1] / temperature
            if top_k:
                values, indices = logits.topk(min(top_k, VOCAB_SIZE), dim=-1)
                choice = torch.multinomial(values.softmax(dim=-1), 1)
                token = indices.gather(-1, choice)
            else:
                token = logits.argmax(dim=-1, keepdim=True)
            output.append(token)
            inputs = torch.cat((inputs, self.base.transformer.wte(token)), dim=1)
        return torch.cat(output, dim=1)[:, None]


class PianoModel(PreTrainedModel):
    config_class = GPT2Config

    def __init__(self, config: Optional[GPT2Config] = None, stage: Optional[int] = None) -> None:
        sketch_config, refinement_config = model_configs()
        config = config or sketch_config
        stage = stage if stage is not None else getattr(config, "acg_stage", 1)
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2.")
        if hasattr(config, "acg_refinement_config"):
            refinement_config = GPT2Config(**config.acg_refinement_config)
        super().__init__(config)
        self.stage = stage
        self.config.acg_stage = stage
        self.config.acg_refinement_config = refinement_config.to_dict()
        self.sketch_decoder = SketchDecoder(config)
        self.refinement_decoder = RefinementDecoder(refinement_config)

    def forward(self, tokens, targets, time_signature, thumb_len):
        if tokens.shape[0] != 1:
            raise ValueError("Variable-length training currently requires batch size one.")
        hidden = self.sketch_decoder(tokens[:, :-1], time_signature, thumb_len)
        start = 1 if self.stage == 1 else int(thumb_len.item()) + 2
        return self.refinement_decoder(hidden[:, start:], targets)

    @torch.inference_mode()
    def generate(
        self,
        prompt: Optional[torch.Tensor] = None,
        sketch_groups: int = 16,
        time_signature: int = 4,
        max_new_groups: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 10,
    ) -> torch.Tensor:
        if temperature <= 0 or top_k < 0:
            raise ValueError("temperature must be positive and top_k must be nonnegative.")
        if not 0 <= time_signature < TIME_SIGNATURE_CLASSES:
            raise ValueError("Invalid time signature index.")
        if prompt is None:
            prompt = torch.empty((1, 0, GROUP_SIZE), dtype=torch.long, device=self.device)
        else:
            prompt = torch.as_tensor(prompt, dtype=torch.long, device=self.device)
            if prompt.ndim == 2:
                prompt = prompt.unsqueeze(0)
        if prompt.ndim != 3 or prompt.shape[0] != 1 or prompt.shape[2] != GROUP_SIZE:
            raise ValueError("Expected a single prompt with 44 tokens per group.")
        if prompt.numel() and (prompt.min() < 0 or prompt.max() >= VOCAB_SIZE):
            raise ValueError("Prompt contains tokens outside the vocabulary.")
        if self.stage == 1:
            if not 1 <= sketch_groups < MAX_THUMB_LENGTH - 1:
                raise ValueError("Sketch length must be between 1 and 126 groups.")
            condition_length = sketch_groups + 1
            if prompt.shape[1] > sketch_groups:
                raise ValueError("The prompt exceeds the requested sketch length.")
            context = prompt
            limit = sketch_groups - prompt.shape[1]
        else:
            if prompt.shape[1] == 0:
                raise ValueError("Stage two requires a nonempty sketch.")
            condition_length = prompt.shape[1]
            separator = torch.full((1, 1, GROUP_SIZE), SEPARATOR_TOKEN, device=self.device)
            context = torch.cat((prompt, separator), dim=1)
            limit = (
                max_new_groups
                if max_new_groups is not None
                else condition_length * SKETCH_FACTOR + 1
            )
        if not 0 <= condition_length < MAX_THUMB_LENGTH or limit < 0:
            raise ValueError("Requested sequence length is outside the model's supported range.")
        signature = torch.tensor([[time_signature]], device=self.device)
        length = torch.tensor([[condition_length]], device=self.device)
        output = []
        for _ in range(limit):
            if context.shape[1] + 2 > self.config.n_positions:
                raise ValueError("Generation exceeds the model's position capacity.")
            feature = self.sketch_decoder(context, signature, length)[:, -1:]
            tokens = self.refinement_decoder.generate(feature, temperature, top_k)
            if (tokens == EOS_TOKEN).any():
                break
            output.append(tokens)
            context = torch.cat((context, tokens), dim=1)
        generated = torch.cat(output, dim=1) if output else prompt[:, :0]
        return torch.cat((prompt, generated), dim=1) if self.stage == 1 else generated
