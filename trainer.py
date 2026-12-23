import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from config import TrainingConfig
from dataset import PianoDataset
from model import PianoModel
from utils import load_checkpoint


def train(config: TrainingConfig) -> None:
    model = PianoModel(stage=config.stage)
    if config.initial_checkpoint:
        load_checkpoint(model, config.initial_checkpoint)
    loader = DataLoader(
        PianoDataset(config.data_dir, config.stage),
        batch_size=1,
        shuffle=True,
        num_workers=config.num_workers,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=len(loader) * config.num_epochs,
    )
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=str(config.log_dir),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    accelerator.init_trackers(config.training_name)
    global_step = 0
    destination = config.output_dir / config.training_name

    def save(suffix: str) -> None:
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            path = destination / suffix
            accelerator.unwrap_model(model).save_pretrained(path)

    try:
        for epoch in range(config.num_epochs):
            model.train()
            progress = tqdm(
                loader, desc=f"Epoch {epoch + 1}", disable=not accelerator.is_main_process
            )
            for batch in progress:
                with accelerator.accumulate(model):
                    loss = model(**batch).loss
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                global_step += 1
                logs = {"loss": loss.detach().item(), "lr": scheduler.get_last_lr()[0]}
                progress.set_postfix(**logs)
                if global_step % 5 == 0:
                    accelerator.log(logs, step=global_step)
                if global_step % config.checkpoint_save_steps == 0:
                    save(f"step_{global_step:08d}")
            save(f"epoch_{epoch + 1:03d}")
        save("final")
    finally:
        accelerator.end_training()
