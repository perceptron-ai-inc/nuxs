"""Keep the declared operator signatures that PyTorch's dispatcher erases."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Protocol

    import torch

    class _CustomOp[**P, R](torch.library.CustomOpDef):
        def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...

    def custom_op[**P, R](
        name: str, /, *, mutates_args: Iterable[str]
    ) -> Callable[[Callable[P, R]], _CustomOp[P, R]]: ...

    class _Forward[Ctx, **P, R](Protocol):
        @staticmethod
        def forward(ctx: Ctx, /, *args: P.args, **kwargs: P.kwargs) -> R: ...

    class Function(torch.autograd.Function):
        # apply supplies the context; the remaining arguments and result come from forward.
        @classmethod
        def apply[Ctx, **P, R](cls: type[_Forward[Ctx, P, R]], *args: P.args, **kwargs: P.kwargs) -> R: ...

else:
    from torch.autograd import Function
    from torch.library import custom_op

__all__ = ["Function", "custom_op"]
