#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turn an ONNX graph into C for the hetero_soc board.

The same job DeeployTest/generateNetwork.py does for a single-engine platform,
with three engines and a cost mapper instead. Deeploy is imported as a library
and its Generic parsers, layers, type checkers and code generator are reused
verbatim; nothing in deps/ is patched.

Run from the repository root:

  python pipeline/hetero_platform/generate.py -t <op dir> -d <out dir> [--pin snitch]

It writes the same four files the existing pipeline already builds against --
Network.c, Network.h, testinputs.h, testoutputs.h -- plus mapping.json, which
records the engine each node was given and why.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs

# Captured before the chdir below: Deeploy's code generator has to run with
# DeeployTest as the working directory, so any path the caller gave has to be
# resolved against where they actually were.
CWD = Path.cwd()
ROOT = Path(__file__).resolve().parent.parent.parent
DEEPLOY_TEST = ROOT / "deps" / "deeploy" / "DeeployTest"
sys.path.insert(0, str(DEEPLOY_TEST))
sys.path.insert(0, str(ROOT / "pipeline"))

from testUtils.codeGenerate import generate_test_network  # noqa: E402
from testUtils.typeMapping import infer_type_and_offset  # noqa: E402

from Deeploy.DeeployTypes import _no_verbosity  # noqa: E402
from Deeploy.EngineExtension.NetworkDeployers.EngineColoringDeployer import \
    EngineColoringDeployerWrapper  # noqa: E402
from Deeploy.Targets.Generic.Deployer import GenericDeployer  # noqa: E402
from Deeploy.Targets.Generic.Platform import generic_optimizer  # noqa: E402
from Deeploy.AbstractDataTypes import pointer_class
from Deeploy.CommonExtensions.DataTypes import float32_t

from hetero_platform import progress  # noqa: E402
from hetero_platform.mapper import make_mapper  # noqa: E402
from hetero_platform.deployment import HeteroPlatform  # noqa: E402
from experiment.generated_arguments import generated_mapping_nodes  # noqa: E402


def is_fp32_network(input_types) -> bool:
    """Whether Deeploy inferred every network input as float32.

    The ONNX dtype is not enough: Deeploy picks the element type from the data,
    so an integer test whose tensors are declared float32 still deploys as an
    integer network, and the clusters have no integer kernels for it.
    """
    for ptr in input_types.values():
        referenced = getattr(ptr, "referenced_type", None)
        if getattr(referenced, "type_name", None) != "float32_t":
            return False
    return bool(input_types)


def build_deployer(graph, input_types, input_offsets, state_dir, pin=None, host="cva6"):
    """A Generic deployer made engine-colour-aware, with the cost mapper.

    EngineColoringDeployerWrapper is Deeploy's own mechanism for this: it
    inserts the colouring pass around every lowering pass, and asserts at the
    end that no node was left uncoloured. `host` tells the mapper which
    orchestrator it is placing for.
    """
    platform = HeteroPlatform(fp32_network = is_fp32_network(input_types))
    deployer = GenericDeployer(graph,
                               platform,
                               input_types,
                               generic_optimizer,
                               lambda g: list(g.nodes),
                               name = "DeeployNetwork",
                               default_channels_first = True,
                               deeploy_state_dir = state_dir,
                               input_offsets = input_offsets)
    # The pinned Deeploy wrapper does not expose the mapper it instantiates.
    # Retain the factory class so its narrow last_instance seam can recover the
    # descriptive explanations after colouring without inspecting optimizer
    # internals.
    mapper_factory = make_mapper(pin, host)
    return EngineColoringDeployerWrapper(deployer, mapper_factory), mapper_factory


def has_float_weights(model: onnx.ModelProto) -> bool:
    for init in model.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = onnx.numpy_helper.to_array(init)
            if arr.size and not np.all(arr == np.round(arr)):
                return True

    return False


def main():
    ap = argparse.ArgumentParser(description = __doc__,
                                 formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-t", "--test-dir", required = True,
                    help = "directory holding network.onnx, inputs.npz, outputs.npz")
    ap.add_argument("-d", "--dump-dir", required = True, help = "where to write the C")
    ap.add_argument("--pin", default = None, choices = ["cva6", "snitch", "spatz"],
                    help = "force every node the engine can run onto it, instead "
                           "of letting the cost model choose")
    ap.add_argument("--host", default = "cva6", choices = ["cva6", "ara"],
                    help = "the orchestrator the board carries, which sets the "
                           "rates the host engine is priced at (default: %(default)s)")
    args = ap.parse_args()

    test_dir = Path(args.test_dir)
    if not test_dir.is_absolute():
        test_dir = (CWD / test_dir).resolve()
    dump_dir = Path(args.dump_dir)
    if not dump_dir.is_absolute():
        dump_dir = (CWD / dump_dir).resolve()
    dump_dir.mkdir(parents = True, exist_ok = True)

    graph = gs.import_onnx(onnx.load_model(str(test_dir / "network.onnx")))
    inputs = np.load(test_dir / "inputs.npz")
    outputs = np.load(test_dir / "outputs.npz")

    test_inputs = [inputs[k].reshape(-1).astype(np.float64) for k in inputs.files]
    test_outputs = [outputs[k].reshape(-1).astype(np.float64) for k in outputs.files]

    model = onnx.load_model(str(test_dir / "network.onnx"))
    graph = gs.import_onnx(model)
    float_net = has_float_weights(model)


    # signProp is off: the fp32 path this board targets has no offsets to
    # propagate, and Deeploy's Generic platform is not a signProp platform.
    input_types, input_offsets = {}, {}
    for i, (key, values) in enumerate(zip(inputs.files, test_inputs)):
        if np.prod(values.shape) == 0:
            continue
        if float_net and np.issubdtype(inputs[key].dtype, np.floating):
            input_types[f"input_{i}"] = pointer_class(float32_t)
            input_offsets[f"input_{i}"] = 0
        else:
            _type, offset = infer_type_and_offset(values, False)
            input_types[f"input_{i}"] = _type
            input_offsets[f"input_{i}"] = offset

    deployer, mapper_factory = build_deployer(
        graph,
        input_types,
        input_offsets,
        str(dump_dir / "deeployStates"),
        args.pin,
        args.host,
    )

    # The code transformations run inside prepare(), after lowering and
    # colouring but before code generation, so the progress pass has to read
    # the engine from the live graph rather than from anything collected
    # afterwards. By the time it runs, layers are bound and the colouring pass
    # has written attrs["engine"] on every node -- EngineColoringDeployer
    # asserts as much.
    decided = {}

    def engine_of_node(name):
        layer = deployer.layer_binding.get(name) if deployer.layer_binding else None
        if layer is None:
            return "HES_ENGINE_CVA6", "?"
        engine = layer.node.attrs.get("engine", "cva6")
        decided[name] = {
            "index": progress.index_of(name),
            "engine": engine,
            "op": layer.node.op,
            "layer": layer,
        }
        return progress.ENGINE_MACRO.get(engine, "HES_ENGINE_CVA6"), layer.node.op

    progress.reset()
    progress_pass = progress.HeteroProgressPass(engine_of_node)
    for engine in deployer.platform.engines:
        progress.instrument(engine.mapping, progress_pass)

    deployer.prepare(_no_verbosity)

    generate_test_network(deployer, test_inputs, test_outputs, str(dump_dir), _no_verbosity)

    # Report placement and descriptive decision/generated-dispatch evidence
    # next to the generated code. This does not claim runtime completion or an
    # actual concrete kernel implementation.
    mapper = mapper_factory.last_instance
    explanations = getattr(mapper, "explanations", []) if mapper is not None else []
    placement = generated_mapping_nodes(decided, explanations)
    (dump_dir / "mapping.json").write_text(json.dumps({
        "pin": args.pin,
        "host": args.host,
        "nodes": placement,
    }, indent = 2))

    by_engine = {}
    for entry in placement:
        by_engine.setdefault(entry["engine"], []).append(entry["op"])
    for engine, ops in sorted(by_engine.items()):
        print(f"  {engine:7} {len(ops):3} nodes  {', '.join(sorted(set(ops)))}")
    print(f"  -> {dump_dir.relative_to(ROOT) if dump_dir.is_relative_to(ROOT) else dump_dir}")


if __name__ == "__main__":
    os.chdir(DEEPLOY_TEST)
    main()
