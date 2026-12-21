//! Untimed inspection of the original compiled graph, before any recipe installation.
use super::*;
use alkat::model::{
    assembly::{Executable, FactorRole, OperationKind, Value as Handle},
    tensor::TensorProgram,
};

fn operands(defined: &[Handle], args: &[Handle]) -> Result<Vec<usize>> {
    args.iter()
        .map(|arg| {
            defined
                .iter()
                .position(|v| v == arg)
                .ok_or_else(|| "missing graph operand".into())
        })
        .collect()
}

pub(super) fn tensor(program: &TensorProgram) -> Result<Value> {
    let mut defined = Vec::new();
    let mut nodes = Vec::new();
    for node in program.nodes() {
        let op = match node.operation {
            TensorOperation::Input => "input",
            TensorOperation::Data => "data",
            TensorOperation::Constant => "constant",
            TensorOperation::Unary(U::Neg) => "negative",
            TensorOperation::Unary(U::Tanh) => "tanh",
            TensorOperation::Binary(B::Subtract) => "subtract",
            TensorOperation::Binary(B::Add) => "add",
            TensorOperation::Binary(B::Multiply) => "multiply",
            TensorOperation::Sum => "sum",
            TensorOperation::Reshape => "reshape",
            TensorOperation::Matmul => "matmul",
            TensorOperation::Gather => "gather",
            TensorOperation::Registered => "registered",
            _ => return Err("unsupported corpus dependency".into()),
        };
        nodes.push(
            json!({"op":op, "shape":node.shape.axes(), "active":node.active,
            "args":operands(&defined, &node.inputs)?}),
        );
        defined.push(node.value);
    }
    Ok(json!({"version":1,"region":nodes}))
}

pub(super) fn assembly(model: &Executable, region: &TensorProgram) -> Result<Value> {
    let mut graph = tensor(region)?;
    let mut defined = Vec::new();
    let mut nodes = Vec::new();
    for node in model.graph() {
        let op = match node.operation {
            OperationKind::Parameter(_) => "parameter",
            OperationKind::Constant => "constant",
            OperationKind::Primitive => "primitive",
            OperationKind::Region => "region",
            _ => return Err("unsupported corpus assembly".into()),
        };
        let mut roles = Vec::new();
        for factor in node.factors {
            roles.push(match factor.role() {
                FactorRole::Likelihood => "likelihood",
                FactorRole::Prior => "prior",
                _ => return Err("unsupported corpus factor".into()),
            });
        }
        nodes.push(
            json!({"op":op, "shape":node.shape.axes(), "active":node.active,
            "args":operands(&defined, &node.inputs)?, "roles":roles}),
        );
        defined.push(node.expression);
    }
    graph["assembly"] = json!(nodes);
    Ok(graph)
}
