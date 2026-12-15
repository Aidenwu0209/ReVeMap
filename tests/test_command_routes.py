"""Exercise the public command router without importing cameras or loading weights."""

import sys

import pytest

from revemap import cli, split_cli


@pytest.mark.parametrize("command", sorted(cli._STANDALONE))
def test_advertised_command_routes_to_its_own_help(command, capsys):
    assert command in cli.build_parser().format_help()
    original = sys.argv
    content = original.copy()
    with pytest.raises(SystemExit) as stopped:
        cli.main([command, "--help"])
    assert stopped.value.code == 0
    assert sys.argv is original and sys.argv == content
    # The split tool sends help to a separate process.
    if command != "split-observed-instances":
        assert "usage:" in capsys.readouterr().out


def test_split_propagates_exit_code_and_arguments(monkeypatch):
    seen = []

    def run(args):
        seen.extend(args)
        return 9

    monkeypatch.setattr(split_cli, "run", run)
    args = ("split-observed-instances", "--map", "room 1")
    with pytest.raises(SystemExit) as stopped:
        cli.main(args)
    assert stopped.value.code == 9
    assert seen == list(args[1:])


def test_mapping_defaults_documented_for_the_cli():
    opts = cli.build_parser().parse_args(
        [
            "run-sam3",
            "--manifest",
            "frames.json",
            "--runtime",
            "models.json",
            "--output",
            "result",
        ]
    )
    assert (opts.schedule, opts.vlm, opts.view_policy, opts.stride) == (
        "parallel",
        "qwen3vl_2b_bf16",
        "stride",
        5,
    )
    assert (opts.instance_policy, opts.map_completion) == ("legacy", "anchored")
