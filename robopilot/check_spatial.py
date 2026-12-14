"""Small checks against real V3.5 rows; no model weights or GPU required."""
import torch
from entity_dataset import EntityDataset, collate

from .motion import MotionEncoder, MotionInjector
from .spatial import Layout, masked_flow_loss, unfold


def check():
    torch.manual_seed(35)
    dataset = EntityDataset()
    rows = [0, 577, 1139, 2224, 72549, 1428763]
    samples = [dataset[i] for i in rows]
    batch = collate(samples)
    present = batch["entity_present"]
    layout = Layout.from_present(present)
    assert present.sum(2).tolist() == [[3, 0], [1, 1], [0, 0], [2, 3], [3, 6], [9, 0]]
    for key in ("future_gpm_target", "future_gpm_valid"):
        got = unfold(layout.pack(batch[key]))
        expected = torch.zeros_like(got)
        for j, sample in enumerate(samples):
            for arm in (0, 1):
                for k in range(int(sample["entity_present"][arm].sum())):
                    expected[j, k if arm == 0 else 8-k] = sample[key][:, arm, k]
                expected[j, 9+arm] = sample[key][:, arm, -1]
        assert torch.equal(got, expected)
    assert layout.support[1].any() and not batch["future_gpm_valid"][1].any()
    assert not layout.support[2].any() and batch["action_mask"][2].sum() == 640
    assert batch["action_mask"][1].sum() == 20
    try:
        Layout.from_present(torch.ones(1, 2, 5, dtype=torch.bool))
    except ValueError:
        pass
    else:
        raise AssertionError("Overflow silently accepted")

    # t=77 and 93 see different plans at the same future frame 109.
    old, new = dataset[77], dataset[93]
    assert old["action_mask"].sum() == 640
    assert old["future_gpm_valid"][1, 0, :3, :32].all()
    assert not old["future_gpm_target"][1, 0, :3].any()
    assert new["future_gpm_target"][0, 0, 0].any()
    assert torch.equal(samples[0]["entity_plans"][0], old["entity_plans"][0])

    # A completed zero is supervised; an unknown zero is masked.
    diff = torch.tensor([2., 7.], requires_grad=True)
    m = torch.tensor([True, False])
    loss = masked_flow_loss(diff, torch.zeros_like(diff), m)
    assert loss.item() == 4 and masked_flow_loss(diff, diff, m & False).item() == 0
    loss.backward()
    assert diff.grad.tolist() == [4., 0.]

    enc, inj = MotionEncoder(width=64, heads=4), MotionInjector(1, 64, 128)
    features = enc(batch, layout)
    assert torch.isfinite(features).all() and not features[2].any()
    # Different K and point padding, unchanged static features.
    single = collate(samples[:1])
    one = enc(single, Layout.from_present(single["entity_present"]))
    torch.testing.assert_close(one, features[:1], rtol=1e-4, atol=1e-5)
    changed = {**batch, "entity_paths": batch["entity_paths"].clone()}
    changed["entity_paths"][0, 0, 0, :2] = changed["entity_paths"][0, 0, 0, :2].flip(0)
    assert not torch.allclose(enc(changed, layout)[0], features[0])
    hidden = torch.zeros(len(samples), 360, 128)
    assert not inj(0, features, hidden).any()
    # Nonzero synthetic projection tests gradient flow past the initialization.
    torch.nn.init.normal_(inj.projections[0].weight)
    out = inj(0, features, hidden).view(len(samples), 3, 120, 128)
    assert not out[2].any() and not out[:, :, 80:].any()
    assert torch.equal(out[:, 0], out[:, 2])
    out.square().mean().backward()
    assert enc.path_cnn[0].weight.grad.norm() > 0 and enc.order.weight.grad.norm() > 0
    print("PASS: V3.5", rows, "slot roundtrip, masks, ordered geometry, padding, injector gradients")


if __name__ == "__main__":
    check()
