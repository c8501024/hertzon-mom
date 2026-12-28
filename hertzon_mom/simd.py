"""Vectors of 8 or 16 numbers, raw pointers and atomic counters for numba functions.

Numba turns a loop into vector instructions only when it can prove that this is allowed. The matrix fill of the board
solver (boardfill) works on small groups of numbers, three complex frequencies or eight points, where that mostly
fails. Here such a group is a type of its own: +, -, *, /, comparisons and the functions below act on all its numbers
at once, on every processor that LLVM knows (AVX, AVX-512, NEON).
"""
import operator

from llvmlite import ir
from numba import types
from numba.core import cgutils
from numba.core.typing.templates import AbstractTemplate, infer_global, signature
from numba.extending import intrinsic, lower_builtin, lower_cast, models, register_model
from numba.np.arrayobj import make_array

IR = {types.float32: ir.FloatType(), types.float64: ir.DoubleType(), types.int32: ir.IntType(32),
      types.int64: ir.IntType(64), types.boolean: ir.IntType(1)}


class Vec(types.Type):
    """n numbers of the numba type base."""

    def __init__(self, base, n):
        self.base, self.n = base, n
        super().__init__(name='Vec(%s, %d)' % (base, n))


@register_model(Vec)
class VecModel(models.PrimitiveModel):
    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, ir.VectorType(IR[fe_type.base], fe_type.n))


F8, F16, D8, I8, M8 = Vec(types.float32, 8), Vec(types.float32, 16), Vec(types.float64, 8), Vec(types.int32, 8), \
    Vec(types.boolean, 8)


def _splat(builder, value, n):
    one = builder.insert_element(ir.Constant(ir.VectorType(value.type, n), ir.Undefined), value,
                                 ir.Constant(ir.IntType(32), 0))
    return builder.shuffle_vector(one, one, ir.Constant(ir.VectorType(ir.IntType(32), n), [0] * n))


@lower_cast(types.Float, Vec)
@lower_cast(types.Integer, Vec)
def _from_number(context, builder, fromty, toty, val):
    return _splat(builder, context.cast(builder, val, fromty, toty.base), toty.n)


def _operator(op, method):
    """Lowers op for two vectors, or a vector and a number."""

    @infer_global(op)
    class Template(AbstractTemplate):
        def generic(self, args, kws):
            if len(args) == 2 and any(isinstance(a, Vec) for a in args):
                v = args[0] if isinstance(args[0], Vec) else args[1]
                if all(a == v or isinstance(a, (types.Float, types.Integer)) for a in args):
                    return signature(v, v, v)

    lower_builtin(op, Vec, Vec)(lambda context, builder, sig, args: getattr(builder, method)(*args, flags=('fast',)))


for _op, _method in ((operator.add, 'fadd'), (operator.iadd, 'fadd'), (operator.sub, 'fsub'), (operator.isub, 'fsub'),
                     (operator.mul, 'fmul'), (operator.imul, 'fmul'), (operator.truediv, 'fdiv')):
    _operator(_op, _method)


def _comparison(op, sign):
    @infer_global(op)
    class Template(AbstractTemplate):
        def generic(self, args, kws):
            if any(isinstance(a, Vec) for a in args):
                v = args[0] if isinstance(args[0], Vec) else args[1]
                return signature(Vec(types.boolean, v.n), v, v)

    lower_builtin(op, Vec, Vec)(lambda context, builder, sig, args: builder.fcmp_ordered(sign, *args))


_comparison(operator.lt, '<')
_comparison(operator.gt, '>')


@infer_global(operator.and_)
class _And(AbstractTemplate):
    def generic(self, args, kws):
        if all(isinstance(a, Vec) for a in args):
            return signature(args[0], *args)


lower_builtin(operator.and_, Vec, Vec)(lambda context, builder, sig, args: builder.and_(*args))


@intrinsic
def pointer(typingctx, array):
    """Address of the first number of an array. Numba frees an array after its last use, so use it once more after the
    pointer."""
    def codegen(context, builder, sig, args):
        return make_array(sig.args[0])(context, builder, args[0]).data
    return types.CPointer(array.dtype)(array), codegen


@intrinsic
def shift(typingctx, p, i):
    """The pointer p moved on by i numbers."""
    return p(p, types.intp), lambda context, builder, sig, args: builder.gep(args[0], [args[1]])


def _load(n):
    @intrinsic
    def load(typingctx, p, i):
        v = Vec(p.dtype, n)

        def codegen(context, builder, sig, args):
            t = context.get_value_type(v)
            return builder.load(builder.bitcast(builder.gep(args[0], [args[1]]), t.as_pointer()),
                                align=IR[p.dtype].get_abi_size(context.target_data))
        return v(p, types.intp), codegen
    return load


load8, load16 = _load(8), _load(16)


@intrinsic
def store(typingctx, p, i, v):
    """Writes the numbers of v from p[i] on."""
    def codegen(context, builder, sig, args):
        q = builder.bitcast(builder.gep(args[0], [args[1]]), args[2].type.as_pointer())
        builder.store(args[2], q, align=IR[p.dtype].get_abi_size(context.target_data))
        return context.get_dummy_value()
    return types.none(p, types.intp, v), codegen


@intrinsic
def splat8(typingctx, x):
    """Vector of eight times the number x."""
    return Vec(x, 8)(x), lambda context, builder, sig, args: _splat(builder, args[0], 8)


def _part(first):
    @intrinsic
    def part(typingctx, v):
        def codegen(context, builder, sig, args):
            k = ir.Constant(ir.VectorType(ir.IntType(32), 8), list(range(first, first + 8)))
            return builder.shuffle_vector(args[0], args[0], k)
        return Vec(v.base, 8)(v), codegen
    return part


low, high = _part(0), _part(8)  # the two halves of 16 numbers


@intrinsic
def sqrt8(typingctx, v):
    def codegen(context, builder, sig, args):
        t = args[0].type
        name = 'llvm.sqrt.v%d%s' % (v.n, 'f32' if v.base == types.float32 else 'f64')
        f = cgutils.get_or_insert_function(builder.module, ir.FunctionType(t, [t]), name)
        return builder.call(f, args)
    return v(v), codegen


@intrinsic
def pick(typingctx, mask, a, b):
    """a where the mask is set, b elsewhere."""
    return a(mask, a, b), lambda context, builder, sig, args: builder.select(*args)


@intrinsic
def whole(typingctx, v):
    """The numbers of v cut to integers."""
    t = Vec(types.int32, v.n)
    return t(v), lambda context, builder, sig, args: builder.fptosi(args[0], context.get_value_type(t))


@intrinsic
def single(typingctx, v):
    """Whole numbers as single precision."""
    t = Vec(types.float32, v.n)
    return t(v), lambda context, builder, sig, args: builder.sitofp(args[0], context.get_value_type(t))


@intrinsic
def double(typingctx, v):
    """Single to double precision."""
    t = Vec(types.float64, v.n)
    return t(v), lambda context, builder, sig, args: builder.fpext(args[0], context.get_value_type(t))


@intrinsic
def total(typingctx, v):
    """Sum of the numbers of v."""
    def codegen(context, builder, sig, args):
        s = ir.Constant(IR[v.base], 0.0)
        for k in range(v.n):
            s = builder.fadd(s, builder.extract_element(args[0], ir.Constant(ir.IntType(32), k)), flags=('fast',))
        return s
    return v.base(v), codegen


@intrinsic
def log8(typingctx, v):
    """Natural logarithm of eight positive doubles, relative error about 1e-15."""
    def codegen(context, builder, sig, args):
        b = builder
        real, whole_ = args[0].type, ir.VectorType(ir.IntType(64), 8)
        R = lambda x: ir.Constant(real, [x] * 8)
        W = lambda x: ir.Constant(whole_, [x] * 8)
        F = dict(flags=('fast',))
        bits = b.bitcast(args[0], whole_)
        e = b.sub(b.and_(b.lshr(bits, W(52)), W(0x7ff)), W(1023))
        m = b.bitcast(b.or_(b.and_(bits, W(0xfffffffffffff)), W(0x3ff0000000000000)), real)
        big = b.fcmp_ordered('>', m, R(1.4142135623730951))
        m = b.select(big, b.fmul(m, R(0.5), **F), m)
        e = b.add(e, b.zext(big, whole_))
        s = b.fdiv(b.fsub(m, R(1.0), **F), b.fadd(m, R(1.0), **F), **F)
        z = b.fmul(s, s, **F)
        p = R(1 / 15)
        for k in (13, 11, 9, 7, 5, 3):
            p = b.fadd(b.fmul(p, z, **F), R(1 / k), **F)
        p = b.fadd(b.fmul(p, z, **F), R(1.0), **F)
        return b.fadd(b.fmul(b.sitofp(e, real), R(0.6931471805599453), **F),
                      b.fmul(b.fmul(R(2.0), s, **F), p, **F), **F)
    return v(v), codegen


@intrinsic
def add_packed(typingctx, dst, src):
    """dst += src for eight entries of six numbers in dst and eight (the last two unused) in src."""
    def codegen(context, builder, sig, args):
        b = builder
        t = ir.VectorType(ir.FloatType(), 16)
        d, s = (b.bitcast(p, t.as_pointer()) for p in args)
        at = lambda p, k: b.gep(p, [ir.Constant(ir.IntType(32), k)])
        v = [b.load(at(s, k), align=4) for k in range(4)]
        used = [k for k in range(64) if k % 8 < 6]
        for i in range(3):
            k = used[16 * i:16 * i + 16]
            k = [j - 16 * i for j in k]                      # they lie in v[i] and v[i + 1]
            w = b.shuffle_vector(v[i], v[i + 1], ir.Constant(ir.VectorType(ir.IntType(32), 16), k))
            b.store(b.fadd(b.load(at(d, i), align=4), w, flags=('fast',)), at(d, i), align=4)
        return context.get_dummy_value()
    return types.none(dst, src), codegen


@intrinsic
def take(typingctx, counter, n):
    """Adds n to the counter (pointer to an int64) and returns what it was; safe between threads."""
    def codegen(context, builder, sig, args):
        return builder.atomic_rmw('add', args[0], args[1], 'monotonic')
    return types.int64(counter, types.int64), codegen


@intrinsic
def swap(typingctx, p, value):
    """Writes value (int32) to p and returns what was there, in one step."""
    def codegen(context, builder, sig, args):
        return builder.atomic_rmw('xchg', args[0], args[1], 'acquire' if value.literal_value else 'release')
    if isinstance(value, types.IntegerLiteral):
        return types.int32(p, types.int32), codegen
