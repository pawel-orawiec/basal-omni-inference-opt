import pytest

from basal_opt.serve import DEFAULT_FLAGS, server_args


def test_defaults_are_appended() -> None:
    args = server_args(["--model", "/m", "--port", "9000"])
    assert args[:4] == ["--model", "/m", "--port", "9000"]
    pairs = dict(zip(args[4::2], args[5::2]))
    assert pairs == DEFAULT_FLAGS


def test_matching_values_are_kept_once() -> None:
    args = server_args(["--model", "/m", "--mode", "eager", "--ple-offload=on"])
    assert args.count("--mode") == 1
    assert "--ple-offload" not in args
    assert "--ple-offload=on" in args


@pytest.mark.parametrize(
    "argv",
    [["--mode", "fast"], ["--ple-offload=off"], ["--dtype", "float16"], ["--media"]],
)
def test_conflicting_values_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        server_args(["--model", "/m", *argv])
