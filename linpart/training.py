"""Training of the head."""
import torch

from linpart.backbone import load_backbone, patch_tokens_and_attention
from linpart.data import Images, augment, make_loader, training_transform
from linpart.head import LinPartHead
from linpart.objective import objective


def train(config, metadata, workers):
    """Trains a head on the training images. Returns the backbone, the head and the mean losses of each epoch."""
    torch.manual_seed(config.seed)
    backbone = load_backbone(config.image_size, "cuda")
    head = LinPartHead(config.parts, config.hidden).cuda().train()
    images = Images(metadata, "train", training_transform(config.image_size))
    if len(images) < config.batch_size:
        raise SystemExit(f"{len(images)} training images do not fill one batch of {config.batch_size}.")
    # The order of the images has its own generator, so that it does not depend on the other random draws.
    order = torch.Generator().manual_seed(config.seed * 100003 + 31)
    loader = make_loader(images, config.batch_size, workers, shuffle=True, drop_last=True, generator=order)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    print(f"{len(images)} training images, {sum(p.numel() for p in head.parameters()):,} parameters", flush=True)

    history = []
    for epoch in range(config.epochs):
        totals = {}
        for batch in loader:
            with torch.autocast("cuda", torch.bfloat16):
                batch, valid = augment(batch.cuda(non_blocking=True), config)
                tokens, attention = patch_tokens_and_attention(backbone, batch)
                loss, terms = objective(head, tokens, attention, batch, valid, config)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), config.clip)
            optimizer.step()
            for name, value in {"loss": loss, **terms}.items():
                totals[name] = totals.get(name, 0) + value.detach()
        schedule.step()
        history.append({name: total.item() / len(loader) for name, total in totals.items()})
        print(f"epoch {epoch + 1}/{config.epochs}  " + "  ".join(f"{k} {v:.4f}" for k, v in history[-1].items()),
              flush=True)
    return backbone, head.eval(), history
