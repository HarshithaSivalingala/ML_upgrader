"""
PyTorch legacy -> modern AST transformer.
Applies conservative, minimal-diff rewrites for common deprecated APIs.
"""
import ast
from typing import List, Tuple


class PyTorchASTTransformer(ast.NodeTransformer):
    """Conservative PyTorch API modernizer."""

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.changes_made: List[str] = []

    def transform(self, code: str) -> Tuple[str, List[str]]:
        self.changes_made = []
        tree = ast.parse(code)
        tree = self.visit(tree)
        ast.fix_missing_locations(tree)
        # Python 3.9+.
        new_code = ast.unparse(tree)
        return new_code, self.changes_made.copy()

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        # from torch.autograd import Variable  -> remove Variable import
        if node.module == "torch.autograd":
            aliases = [a for a in node.names if a.name != "Variable"]
            if len(aliases) != len(node.names):
                self.changes_made.append("Removed torch.autograd.Variable import")
            if not aliases:
                return None
            node.names = aliases
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        func_path = self._get_call_path(node.func)

        # Variable(x, requires_grad=True) -> x.requires_grad_(True)
        if func_path == "Variable":
            arg = node.args[0] if node.args else ast.Constant(value=None)
            rg_kw = next((kw for kw in node.keywords if kw.arg == "requires_grad"), None)
            if rg_kw is not None:
                self.changes_made.append("Converted Variable(..., requires_grad=...) to tensor.requires_grad_(...)")
                return ast.Call(
                    func=ast.Attribute(value=arg, attr="requires_grad_", ctx=ast.Load()),
                    args=[rg_kw.value],
                    keywords=[],
                )
            self.changes_made.append("Removed Variable(...) wrapper")
            return arg

        # Remove volatile kwarg (can't safely inject context manager at expression level).
        if any(kw.arg == "volatile" for kw in node.keywords):
            node.keywords = [kw for kw in node.keywords if kw.arg != "volatile"]
            self.changes_made.append("Removed volatile=True (use torch.no_grad() for inference blocks)")

        # torch.cuda.FloatTensor(2, 3) -> torch.empty((2, 3), device='cuda', dtype=torch.float32)
        if func_path == "torch.cuda.FloatTensor":
            shape_arg = node.args[0] if len(node.args) == 1 else ast.Tuple(elts=node.args, ctx=ast.Load())
            self.changes_made.append("Replaced torch.cuda.FloatTensor with torch.empty(..., device='cuda', dtype=torch.float32)")
            return ast.Call(
                func=self._make_attr("torch.empty"),
                args=[shape_arg],
                keywords=[
                    ast.keyword(arg="device", value=ast.Constant(value="cuda")),
                    ast.keyword(arg="dtype", value=self._make_attr("torch.float32")),
                ],
            )

        # F.upsample -> F.interpolate
        if func_path == "F.upsample":
            node.func = self._make_attr("F.interpolate")
            if not any(kw.arg == "align_corners" for kw in node.keywords):
                mode_kw = next((kw for kw in node.keywords if kw.arg == "mode"), None)
                if mode_kw and isinstance(mode_kw.value, ast.Constant) and mode_kw.value.value in {"bilinear", "bicubic"}:
                    node.keywords.append(ast.keyword(arg="align_corners", value=ast.Constant(value=False)))
            self.changes_made.append("Replaced F.upsample with F.interpolate")

        # F.softmax(logits) -> F.softmax(logits, dim=1)
        if func_path == "F.softmax" and not any(kw.arg == "dim" for kw in node.keywords):
            node.keywords.append(ast.keyword(arg="dim", value=ast.Constant(value=1)))
            self.changes_made.append("Added dim=1 to F.softmax")

        # mask.nonzero() -> mask.nonzero(as_tuple=False)
        if func_path.endswith(".nonzero") and not node.args and not any(kw.arg == "as_tuple" for kw in node.keywords):
            node.keywords.append(ast.keyword(arg="as_tuple", value=ast.Constant(value=False)))
            self.changes_made.append("Added as_tuple=False to nonzero()")

        # torch.ByteTensor([...]) -> torch.tensor([...], dtype=torch.bool)
        if func_path in {"torch.ByteTensor", "torch.cuda.ByteTensor"}:
            base_arg = node.args[0] if node.args else ast.List(elts=[], ctx=ast.Load())
            keywords = list(node.keywords)
            keywords.append(ast.keyword(arg="dtype", value=self._make_attr("torch.bool")))
            if func_path == "torch.cuda.ByteTensor":
                keywords.append(ast.keyword(arg="device", value=ast.Constant(value="cuda")))
            self.changes_made.append("Replaced ByteTensor mask with bool tensor")
            return ast.Call(func=self._make_attr("torch.tensor"), args=[base_arg], keywords=keywords)

        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        node = self.generic_visit(node)
        # x.data -> x.detach()
        if node.attr == "data":
            self.changes_made.append("Replaced .data with .detach()")
            return ast.Call(
                func=ast.Attribute(value=node.value, attr="detach", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        return node

    def _get_call_path(self, node: ast.AST) -> str:
        parts = []
        current = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))

    def _make_attr(self, dotted: str) -> ast.AST:
        parts = dotted.split(".")
        cur: ast.AST = ast.Name(id=parts[0], ctx=ast.Load())
        for p in parts[1:]:
            cur = ast.Attribute(value=cur, attr=p, ctx=ast.Load())
        return cur
