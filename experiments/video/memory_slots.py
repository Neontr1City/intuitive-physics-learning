"""Train original GRU and a three-slot variant on identical video histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import torch
from checkpoints import data_for
from torch import nn
from train import DEST, VideoMemory, fit

OUT = DEST / "memory"
ARMS = ("return", "novel")


class Slots(VideoMemory):
    """A shared cell updates three slots; a learned soft address also selects the read."""

    def __init__(self):
        super().__init__("gru")
        self.router = nn.Linear(48, 3)

    def advance(self, slots, code, read):
        weights = self.router(torch.cat([read, code], -1)).softmax(-1).unsqueeze(-1)
        new = self.cell(
            slots.flatten(0, 1), code[:, None, :].expand_as(slots).flatten(0, 1)
        ).view_as(slots)
        slots = torch.lerp(slots, new, weights)
        return slots, (slots * weights).sum(1)

    def forward(self, history, query, record=False):
        codes = self.encoder(history)
        slots = codes.new_zeros(len(codes), 3, 24)
        read = slots[:, 0]
        states = []
        for code in codes.unbind(1):
            slots, read = self.advance(slots, code, read)
            states.append(read)
        inputs = torch.cat(
            (query[:, None].expand(-1, len(states), -1), torch.stack(states, 1)), -1
        )
        return self.readout(inputs).squeeze(-1), None


def train(task):
    arm, seed = task
    torch.set_num_threads(1)
    data = data_for(arm, seed)
    for name in ("gru", "slots"):
        torch.manual_seed(seed)
        model = fit(seed, data, Slots() if name == "slots" else VideoMemory("gru"))
        torch.save(model.state_dict(), OUT / f"{name}_{arm}_{seed}.pt")
        print(name, arm, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(p.parse_args().jobs) as pool:
        list(pool.map(train, [(a, s) for s in range(1, 6) for a in ARMS]))
