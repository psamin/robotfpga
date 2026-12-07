"""axi_qos.py on its fake register file (the board's boot values): no /dev/mem, runs on the laptop.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_axi_qos.py      (or python -m pytest on it)
"""

import contextlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga.board import axi_qos as Q  # noqa: E402


class pytest:  # noqa: N801 - the one pytest helper used here, without needing pytest installed
    @staticmethod
    @contextlib.contextmanager
    def raises(exc, match=None):
        try:
            yield
        except exc as e:
            if match and not re.search(match, str(e)):
                raise AssertionError(f"{e!r} does not match {match!r}") from e
            return
        raise AssertionError(f"{exc} not raised")


def test_boot_image_is_profile_boot():
    m = Q.FakeMem()
    assert Q.current_profile(m) == "boot"
    assert Q.show(m)["differs_from_boot"] == {}


def test_apply_writes_only_named_fields_and_is_idempotent():
    m = Q.FakeMem()
    r = Q.apply(m, Q.profile("io15"))
    assert r == {"hpc0.rdqos": (0, 15), "hpc0.wrqos": (0, 15)}
    assert sorted(a for a, _ in m.writes) == [0xFD360008, 0xFD36001C]
    assert Q.current_profile(m) == "io15"
    n = len(m.writes)
    Q.apply(m, Q.profile("io15"))  # same values: nothing written again
    assert len(m.writes) == n
    # RDCTRL / WRCTRL and every other port untouched
    assert m.regs[0xFD360000] == Q.RDCTRL_BOARD and m.regs[0xFD380008] == 0


def test_groups_expand_and_restore():
    m = Q.FakeMem()
    Q.apply(m, Q.parse_sets(["hp.rdqos=8", "hpc0.wrqos=15"]))
    assert [m.regs[Q.AFIFM[p] + 8] for p in ("hp0", "hp1", "hp2", "hp3")] == [8] * 4
    assert m.regs[Q.AFIFM["hpc0"] + 8] == 0 and m.regs[Q.AFIFM["hpc0"] + 0x1C] == 15
    Q.apply(m, Q.profile("boot"), idle=True)
    assert Q.current_profile(m) == "boot"


def test_issue_needs_idle():
    m = Q.FakeMem()
    with pytest.raises(RuntimeError, match="idle"):
        Q.apply(m, Q.profile("iss16"))
    assert m.writes == []
    Q.apply(m, Q.profile("iss16"), idle=True)
    assert m.regs[0xFD360004] == 15 and m.regs[0xFD380004] == 15
    assert Q.main(["restore", "--fake"]) == 0  # a fresh fake: boot already, nothing to do


def test_refuses_unexpected_values():
    regs = Q.boot_image()
    regs[0xFD360000] = Q.RDCTRL_BOARD | 0x4  # FABRIC_QOS_EN: the static QoS would not apply
    m = Q.FakeMem(regs)
    with pytest.raises(RuntimeError, match="FABRIC_QOS_EN"):
        Q.apply(m, Q.profile("io15"))
    regs = Q.boot_image()
    regs[0xFD3A0008] = 0x30  # reserved bits in a QoS register
    m = Q.FakeMem(regs)
    with pytest.raises(RuntimeError, match="reserved"):
        Q.apply(m, Q.profile("fpga15"))
    assert m.writes == []


def test_rejects_unused_ports_and_ranges():
    m = Q.FakeMem()
    for bad in (["hpc1.rdqos=15"], ["lpd.rdqos=1"], ["hpc0.rdqos=16"], ["hpc0.rdctrl=0"]):
        with pytest.raises((ValueError, KeyError)):
            Q.apply(m, Q.parse_sets(bad))
    assert m.writes == []


def test_apu_field():
    m = Q.FakeMem()
    Q.apply(m, Q.parse_sets(["apu.arqos=0", "apu.awqos=0"]))  # already 0: no write
    assert m.writes == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"PASS: {len(tests)} axi_qos tests")
