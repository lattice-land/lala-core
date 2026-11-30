// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/formula_arena.hpp"
#include "ground_eval.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;
using Arena = FormulaArena<standard_allocator>;
using T = Term<standard_allocator>;

namespace {
  /** Formulas built in an arena, without flattening (to see what the algorithms do). */
  struct Builder {
    Arena a;
    Ref x = Ref::var(SymID("x"));
    Ref y = Ref::var(SymID("y"));
    Ref z = Ref::var(SymID("z"));
    Ref b = Ref::var(SymID("b"));
    Ref t = Ref::boolean(true);
    Ref f = Ref::boolean(false);
    Ref k(logic_int v) { return a.make_int(v); }
    Ref op(Sig s, std::initializer_list<Ref> cs) { return a.make(s, cs, false); }
    Ref op(SymID s, std::initializer_list<Ref> cs) { return a.make(s, cs, false); }
    Ref set(std::initializer_list<logic_int> bounds) {
      battery::vector<Ref> bs;
      for(auto v : bounds) { bs.push_back(a.make_int(v)); }
      return a.make_set(battery::span<const Ref>(bs.data(), bs.size()));
    }
    ::testing::AssertionResult same(Ref actual, Ref expected) {
      if(a.equal(actual, expected)) { return ::testing::AssertionSuccess(); }
      ::testing::internal::CaptureStdout();
      a.print(actual);
      printf(" instead of ");
      a.print(expected);
      return ::testing::AssertionFailure() << ::testing::internal::GetCapturedStdout();
    }
  };
}

/* --- eval --- */

TEST(ArenaEval, Logical) {
  Builder B;
  Ref p = B.op(ZLEQ, {B.x, B.k(1)});
  EXPECT_TRUE(B.same(eval(B.a, B.op(AND, {p, B.t})), p));
  EXPECT_TRUE(B.same(eval(B.a, B.op(AND, {p, B.f})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(AND, {B.t, B.t})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(OR, {p, B.t})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(OR, {B.f, B.f})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IMPLY, {B.t, p})), p));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IMPLY, {B.f, p})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IMPLY, {p, B.t})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IMPLY, {p, B.f})), B.op(ZGT, {B.x, B.k(1)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(EQUIV, {B.t, p})), p));
  EXPECT_TRUE(B.same(eval(B.a, B.op(EQUIV, {B.f, p})), B.op(NOT, {p})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(EQUIV, {B.t, B.k(0)})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(NOT, {B.op(NOT, {B.b})})), B.b));
  EXPECT_TRUE(B.same(eval(B.a, B.op(NOT, {B.k(3)})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(XOR, {B.t, B.f})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ITE, {B.t, B.k(1), B.k(2)})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ITE, {B.f, B.k(1), B.k(2)})), B.k(2)));
}

TEST(ArenaEval, Arithmetic) {
  Builder B;
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZADD, {B.x, B.k(1), B.k(2)})), B.op(ZADD, {B.x, B.k(3)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZADD, {B.k(1), B.k(2)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZADD, {B.x, B.k(2), B.k(-2)})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZADD, {B.t, B.k(2)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZMUL, {B.x, B.k(0)})), B.k(0)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZMUL, {B.x, B.k(-1)})), B.op(ZNEG, {B.x})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZMUL, {B.x, B.k(2), B.k(3)})), B.op(ZMUL, {B.x, B.k(6)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZSUB, {B.x, B.k(0)})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZSUB, {B.k(0), B.x})), B.op(ZNEG, {B.x})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZSUB, {B.k(5), B.k(7)})), B.k(-2)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZNEG, {B.op(ZNEG, {B.x})})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZABS, {B.k(-3)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZMIN, {B.k(2), B.k(3)})), B.k(2)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZMAX, {B.k(2), B.k(3)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZFDIV, {B.k(-7), B.k(2)})), B.k(-4)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZTDIV, {B.k(-7), B.k(2)})), B.k(-3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZEDIV, {B.x, B.k(1)})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZCDIV, {B.k(0), B.x})), B.k(0)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZEMOD, {B.k(-7), B.k(2)})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZTMOD, {B.k(-7), B.k(2)})), B.k(-1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZPOW, {B.x, B.k(0)})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZPOW, {B.k(2), B.k(10)})), B.k(1024)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(BOOL2INT, {B.t})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(INT2BOOL, {B.k(0)})), B.f));
  // A division or a modulo by zero is undefined: it is not evaluated (on both representations).
  for(Sig sig : {ZTDIV, ZFDIV, ZCDIV, ZEDIV, ZTMOD, ZFMOD, ZCMOD, ZEMOD}) {
    Ref d = B.op(sig, {B.k(3), B.k(0)});
    EXPECT_EQ(eval(B.a, d), d);
    F fd = F::make_binary(F::make_z(3), sig, F::make_z(0));
    EXPECT_EQ(eval(fd), fd);
  }
  // Results that do not fit in a reference.
  EXPECT_EQ(B.a.int_value(eval(B.a, B.op(ZMUL, {B.k(1 << 20), B.k(1 << 20)}))), logic_int(1) << 40);
}

TEST(ArenaEval, Comparisons) {
  Builder B;
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZLEQ, {B.k(1), B.k(2)})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZGT, {B.k(1), B.k(2)})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZEQ, {B.op(ZADD, {B.x, B.op(ZNEG, {B.y})}), B.k(0)})), B.op(ZEQ, {B.x, B.y})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZNEQ, {B.op(ZADD, {B.x, B.op(ZNEG, {B.y})}), B.k(0)})), B.op(ZNEQ, {B.x, B.y})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZNEQ, {B.op(ZADD, {B.x, B.k(2)}), B.k(5)})), B.op(ZNEQ, {B.x, B.k(3)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZNEQ, {B.k(3), B.op(ZNEG, {B.x})})), B.op(ZNEQ, {B.k(-3), B.x})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZNEQ, {B.op(ZNEG, {B.x}), B.k(3)})), B.op(ZNEQ, {B.x, B.k(-3)})));
  // A Boolean and an integer are different constants.
  EXPECT_TRUE(B.same(eval(B.a, B.op(ZEQ, {B.k(1), B.t})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(EQ, {B.set({1, 3}), B.set({1, 3})})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IN, {B.k(2), B.set({1, 3})})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IN, {B.k(4), B.set({1, 3, 5, 5})})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(IN, {B.x, B.set({})})), B.f));
}

TEST(ArenaEval, UnchangedFormulasAreNotCopied) {
  Builder B;
  Ref f = B.op(AND, {B.op(ZLEQ, {B.x, B.k(3)}), B.op(ZEQ, {B.x, B.op(ZADD, {B.y, B.k(2)})}), B.op(SymID("search"), {B.x})});
  size_t bytes = B.a.bytes();
  EXPECT_EQ(eval(B.a, f), f);
  EXPECT_EQ(B.a.bytes(), bytes);
  // A nested conjunction is merged (as `TFormula::make_nary`), hence rebuilt.
  Ref g = B.op(AND, {B.b, B.op(AND, {B.op(ZLEQ, {B.x, B.k(3)}), B.op(ZGEQ, {B.x, B.k(0)})})});
  Ref eg = eval(B.a, g);
  EXPECT_EQ(B.a.arity(eg), 3);
}

TEST(ArenaEval, Stage) {
  Builder B;
  Ref p = B.op(ZLEQ, {B.x, B.k(1)});
  Ref q = B.op(ZLEQ, {B.y, B.k(2)});
  Ref r = B.op(ZLEQ, {B.z, B.k(3)});
  B.a.push_root(p);
  B.a.push_root(B.op(AND, {B.t, B.op(ZLEQ, {B.k(1), B.k(2)})}));
  B.a.push_root(B.op(AND, {q, B.op(OR, {r, B.f})}), false);
  eval(B.a);
  ASSERT_EQ(B.a.roots().size(), 3);
  EXPECT_EQ(B.a.roots()[0], p);   // Unchanged roots keep their reference.
  EXPECT_TRUE(B.same(B.a.roots()[1], q));
  EXPECT_TRUE(B.same(B.a.roots()[2], r));
  // A false root makes the formula false; only true roots give an empty conjunction.
  B.a.push_root(B.op(ZEQ, {B.k(1), B.k(2)}));
  eval(B.a);
  ASSERT_EQ(B.a.roots().size(), 1);
  EXPECT_EQ(B.a.roots()[0], B.f);
  B.a.clear_roots();
  B.a.push_root(B.t);
  B.a.push_root(B.op(ZLEQ, {B.k(0), B.k(1)}));
  eval(B.a);
  EXPECT_TRUE(B.a.roots().empty());
}

/* --- negate, normalize, decompositions --- */

TEST(ArenaNegate, Rules) {
  Builder B;
  Ref p = B.op(ZLEQ, {B.x, B.k(1)});
  Ref q = B.op(ZEQ, {B.y, B.k(2)});
  EXPECT_TRUE(B.same(*negate(B.a, p), B.op(ZGT, {B.x, B.k(1)})));
  EXPECT_TRUE(B.same(*negate(B.a, q), B.op(ZNEQ, {B.y, B.k(2)})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(EQ, {B.b, B.t})), B.op(EQ, {B.b, B.f})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(AND, {p, q})), B.op(OR, {B.op(ZGT, {B.x, B.k(1)}), B.op(ZNEQ, {B.y, B.k(2)})})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(OR, {p, q})), B.op(AND, {B.op(ZGT, {B.x, B.k(1)}), B.op(ZNEQ, {B.y, B.k(2)})})));
  EXPECT_TRUE(B.same(*negate(B.a, B.b), B.op(NOT, {B.b})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(NOT, {p})), p));
  EXPECT_TRUE(B.same(*negate(B.a, B.t), B.f));
  Ref in = B.op(IN, {B.x, B.set({1, 3})});
  EXPECT_TRUE(B.same(*negate(B.a, in), B.op(NOT, {in})));
  EXPECT_FALSE(negate(B.a, B.op(ZADD, {B.x, B.y})).has_value());
  EXPECT_FALSE(negate(B.a, B.op(AND, {p, B.op(XOR, {B.b, B.t})})).has_value());
}

TEST(ArenaNormalize, Rules) {
  Builder B;
  battery::vector<Ref> extra;
  EXPECT_TRUE(B.same(normalize(B.a, B.op(NOT, {B.b}), extra), B.op(ZEQ, {B.b, B.k(0)})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(NOT, {B.op(ZLEQ, {B.x, B.k(1)})}), extra), B.op(ZGT, {B.x, B.k(1)})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(ZLEQ, {B.k(3), B.x}), extra), B.op(ZGEQ, {B.x, B.k(3)})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(ZLT, {B.op(ZADD, {B.x, B.k(1)}), B.y}), extra), B.op(ZGT, {B.y, B.op(ZADD, {B.x, B.k(1)})})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(IN, {B.x, B.set({2, 2})}), extra), B.op(ZEQ, {B.x, B.k(2)})));
  // `not` of a formula without negation stays.
  Ref nx = B.op(NOT, {B.op(XOR, {B.b, B.t})});
  EXPECT_TRUE(B.same(normalize(B.a, nx, extra), nx));
  EXPECT_TRUE(extra.empty());
  // The objectives and the extended symbols are collected at the top of conjunctions only.
  Ref min = B.op(MINIMIZE, {B.x});
  Ref search = B.op(SymID("search"), {B.x});
  Ref inner = B.op(SymID("inner"), {});
  normalize(B.a, B.op(AND, {min, B.op(AND, {search}), B.op(OR, {B.b, inner})}), extra);
  ASSERT_EQ(extra.size(), 2);
  EXPECT_EQ(extra[0], min);
  EXPECT_EQ(extra[1], search);
}

TEST(ArenaNormalize, Stage) {
  Builder B;
  Ref min = B.op(MINIMIZE, {B.x});
  B.a.push_root(B.op(ZLEQ, {B.k(3), B.x}));
  B.a.push_root(min);
  B.a.push_root(B.op(ZEQ, {B.y, B.k(2)}));
  battery::vector<Ref> extra;
  Ref unchanged = B.a.roots()[2];
  normalize(B.a, extra);
  ASSERT_EQ(B.a.roots().size(), 3);
  EXPECT_TRUE(B.same(B.a.roots()[0], B.op(ZGEQ, {B.x, B.k(3)})));
  EXPECT_EQ(B.a.roots()[2], unchanged);
  ASSERT_EQ(extra.size(), 1);
  EXPECT_EQ(extra[0], min);
}

TEST(ArenaDecompose, Rules) {
  Builder B;
  EXPECT_TRUE(B.same(decompose_in_constraint(B.a, B.op(IN, {B.x, B.set({1, 3, 5, 5})})),
    B.op(OR, {B.op(AND, {B.op(ZGEQ, {B.x, B.k(1)}), B.op(ZLEQ, {B.x, B.k(3)})}), B.op(ZEQ, {B.x, B.k(5)})})));
  EXPECT_TRUE(B.same(decompose_in_constraint(B.a, B.op(IN, {B.x, B.set({2, 2})})), B.op(ZEQ, {B.x, B.k(2)})));
  EXPECT_TRUE(B.same(decompose_arith_neq_constraint(B.a, B.op(ZNEQ, {B.x, B.y})), B.op(OR, {B.op(ZLT, {B.x, B.y}), B.op(ZGT, {B.x, B.y})})));
  Ref p = B.op(ZLEQ, {B.x, B.y});
  EXPECT_EQ(decompose_arith_neq_constraint(B.a, p), p);
  EXPECT_EQ(decompose_in_constraint(B.a, p), p);
  EXPECT_TRUE(B.same(make_v_op_z(B.a, SymID("x"), ZLEQ, 4), B.op(ZLEQ, {B.x, B.k(4)})));
}

/* --- Same results as the `TFormula` algorithms (differential tests, removed with `TFormula`) --- */

TEST(ArenaAlgorithms, SameAsTFormula) {
  RandomFormulas gen(42);
  for(int i = 0; i < 1000; ++i) {
    F f = gen.bool_term(4);
    Arena a;
    Ref r = from_tformula(f, a);
    EXPECT_EQ(to_tformula(a, eval(a, r)), eval(f)) << "eval";
    auto nt = negate(f);
    auto na = negate(a, r);
    ASSERT_EQ(nt.has_value(), na.has_value());
    if(nt.has_value()) {
      EXPECT_EQ(to_tformula(a, *na), *nt) << "negate";
    }
    battery::vector<F> extra_t;
    battery::vector<Ref> extra_a;
    EXPECT_EQ(to_tformula(a, normalize(a, r, extra_a)), normalize(f, extra_t)) << "normalize";
    EXPECT_EQ(extra_a.size(), extra_t.size());
    EXPECT_EQ(to_tformula(a, decompose_in_constraint(a, r)), decompose_in_constraint(f));
    EXPECT_EQ(to_tformula(a, decompose_arith_neq_constraint(a, r)), decompose_arith_neq_constraint(f));
  }
}

TEST(ArenaAlgorithms, StageSameAsTFormula) {
  RandomFormulas gen(7);
  for(int i = 0; i < 300; ++i) {
    F::Sequence seq;
    for(int j = 0; j < 4; ++j) {
      seq.push_back(gen.bool_term(3));
    }
    F f = F::make_nary(AND, std::move(seq));
    Arena a;
    roots_from_tformula(f, a);
    eval(a);
    F e = eval(f);
    if(e.is(F::Seq) && e.sig() == AND && e.seq().size() == 1) { e = e.seq(0); }
    EXPECT_EQ(to_tformula(a), e);
  }
}

/* --- The transformations preserve the meaning of the formulas --- */

TEST(ArenaAlgorithms, SameMeaning) {
  auto assignments = small_assignments();
  RandomFormulas gen(2026);
  for(int i = 0; i < 300; ++i) {
    F f = gen.bool_term(4);
    Arena a;
    Ref r = from_tformula(f, a);
    T tf(a, r);
    Ref e = eval(a, r);
    EXPECT_TRUE(same_meaning(tf, T(a, e), assignments)) << "eval";
    battery::vector<Ref> extra;
    Ref n = normalize(a, r, extra);
    EXPECT_TRUE(same_meaning(tf, T(a, n), assignments)) << "normalize";
    auto neg = negate(a, r);
    if(neg.has_value()) {
      EXPECT_TRUE(same_meaning(T(a, a.make(NOT, {r})), T(a, *neg), assignments)) << "negate";
    }
    EXPECT_TRUE(same_meaning(tf, T(a, decompose_in_constraint(a, r)), assignments)) << "decompose_in";
    EXPECT_TRUE(same_meaning(tf, T(a, decompose_arith_neq_constraint(a, r)), assignments)) << "decompose_neq";
    // The integer terms keep their value.
    F g = gen.int_term(3);
    Ref rg = from_tformula(g, a);
    EXPECT_TRUE(same_meaning(T(a, rg), T(a, eval(a, rg)), assignments, false)) << "eval of an integer term";
  }
}
