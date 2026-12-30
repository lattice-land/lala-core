// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ast.hpp"
#include "ground_eval.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
  /** Formulas built in an arena, without flattening (to see what the algorithms do). */
  struct Builder {
    Arena a;
    Term x = Term::var(SymID("x"));
    Term y = Term::var(SymID("y"));
    Term z = Term::var(SymID("z"));
    Term b = Term::var(SymID("b"));
    Term t = Term::boolean(true);
    Term f = Term::boolean(false);
    Term k(logic_int v) { return a.make_int(v); }
    Term op(SymID s, std::initializer_list<Term> cs) { return a.make(s, cs, false); }
    Term set(std::initializer_list<logic_int> bounds) {
      battery::vector<Term> bs;
      for(auto v : bounds) { bs.push_back(a.make_int(v)); }
      return a.make_set(battery::span<const Term>(bs.data(), bs.size()));
    }
    ::testing::AssertionResult same(Term actual, Term expected) {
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

/** The constants are folded only if the result is representable. */
TEST(ArenaEval, NoOverflow) {
  Builder B;
  const logic_int big = 1LL << 62;
  Term sum = B.op(sig::ZADD, {B.k(big), B.k(big)});
  EXPECT_TRUE(B.same(eval(B.a, sum), B.op(sig::ZADD, {B.k(big), B.k(big)})));
  Term prod = B.op(sig::ZMUL, {B.k(big), B.k(4)});
  EXPECT_TRUE(B.same(eval(B.a, prod), B.op(sig::ZMUL, {B.k(4), B.k(big)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZSUB, {B.k(-big), B.k(big + 1)})), B.op(sig::ZSUB, {B.k(-big), B.k(big + 1)})));
  Term pow = B.op(sig::ZPOW, {B.k(2), B.k(64)});
  EXPECT_TRUE(B.same(eval(B.a, pow), B.op(sig::ZPOW, {B.k(2), B.k(64)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZADD, {B.k(big), B.k(big - 2)})), B.k(big + (big - 2))));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZMUL, {B.k(1LL << 32), B.k(-3)})), B.k(-3 * (1LL << 32))));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZPOW, {B.k(-2), B.k(61)})), B.k(-(1LL << 61))));
}

TEST(ArenaEval, Logical) {
  Builder B;
  Term p = B.op(sig::ZLEQ, {B.x, B.k(1)});
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::AND, {p, B.t})), p));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::AND, {p, B.f})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::AND, {B.t, B.t})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::OR, {p, B.t})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::OR, {B.f, B.f})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IMPLY, {B.t, p})), p));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IMPLY, {B.f, p})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IMPLY, {p, B.t})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IMPLY, {p, B.f})), B.op(sig::ZGT, {B.x, B.k(1)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::EQUIV, {B.t, p})), p));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::EQUIV, {B.f, p})), B.op(sig::NOT, {p})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::EQUIV, {B.t, B.k(0)})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::NOT, {B.op(sig::NOT, {B.b})})), B.b));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::NOT, {B.k(3)})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::XOR, {B.t, B.f})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ITE, {B.t, B.k(1), B.k(2)})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ITE, {B.f, B.k(1), B.k(2)})), B.k(2)));
}

TEST(ArenaEval, Arithmetic) {
  Builder B;
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZADD, {B.x, B.k(1), B.k(2)})), B.op(sig::ZADD, {B.x, B.k(3)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZADD, {B.k(1), B.k(2)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZADD, {B.x, B.k(2), B.k(-2)})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZADD, {B.t, B.k(2)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZMUL, {B.x, B.k(0)})), B.k(0)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZMUL, {B.x, B.k(-1)})), B.op(sig::ZNEG, {B.x})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZMUL, {B.x, B.k(2), B.k(3)})), B.op(sig::ZMUL, {B.x, B.k(6)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZSUB, {B.x, B.k(0)})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZSUB, {B.k(0), B.x})), B.op(sig::ZNEG, {B.x})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZSUB, {B.k(5), B.k(7)})), B.k(-2)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZNEG, {B.op(sig::ZNEG, {B.x})})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZABS, {B.k(-3)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZMIN, {B.k(2), B.k(3)})), B.k(2)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZMAX, {B.k(2), B.k(3)})), B.k(3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZFDIV, {B.k(-7), B.k(2)})), B.k(-4)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZTDIV, {B.k(-7), B.k(2)})), B.k(-3)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZEDIV, {B.x, B.k(1)})), B.x));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZCDIV, {B.k(0), B.x})), B.k(0)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZEMOD, {B.k(-7), B.k(2)})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZTMOD, {B.k(-7), B.k(2)})), B.k(-1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZPOW, {B.x, B.k(0)})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZPOW, {B.k(2), B.k(10)})), B.k(1024)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::BOOL2INT, {B.t})), B.k(1)));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::INT2BOOL, {B.k(0)})), B.f));
  // A division or a modulo by zero is undefined: it is not evaluated.
  for(SymID sig : {sig::ZTDIV, sig::ZFDIV, sig::ZCDIV, sig::ZEDIV, sig::ZTMOD, sig::ZFMOD, sig::ZCMOD, sig::ZEMOD}) {
    Term d = B.op(sig, {B.k(3), B.k(0)});
    EXPECT_EQ(eval(B.a, d), d);
  }
  // Results that do not fit in a `Term`.
  EXPECT_EQ(B.a.int_value(eval(B.a, B.op(sig::ZMUL, {B.k(1 << 20), B.k(1 << 20)}))), logic_int(1) << 40);
}

TEST(ArenaEval, Comparisons) {
  Builder B;
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZLEQ, {B.k(1), B.k(2)})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZGT, {B.k(1), B.k(2)})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZEQ, {B.op(sig::ZADD, {B.x, B.op(sig::ZNEG, {B.y})}), B.k(0)})), B.op(sig::ZEQ, {B.x, B.y})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZNEQ, {B.op(sig::ZADD, {B.x, B.op(sig::ZNEG, {B.y})}), B.k(0)})), B.op(sig::ZNEQ, {B.x, B.y})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZNEQ, {B.op(sig::ZADD, {B.x, B.k(2)}), B.k(5)})), B.op(sig::ZNEQ, {B.x, B.k(3)})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZNEQ, {B.k(3), B.op(sig::ZNEG, {B.x})})), B.op(sig::ZNEQ, {B.k(-3), B.x})));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZNEQ, {B.op(sig::ZNEG, {B.x}), B.k(3)})), B.op(sig::ZNEQ, {B.x, B.k(-3)})));
  // A Boolean and an integer are different constants.
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::ZEQ, {B.k(1), B.t})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::EQ, {B.set({1, 3}), B.set({1, 3})})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IN, {B.k(2), B.set({1, 3})})), B.t));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IN, {B.k(4), B.set({1, 3, 5, 5})})), B.f));
  EXPECT_TRUE(B.same(eval(B.a, B.op(sig::IN, {B.x, B.set({})})), B.f));
}

TEST(ArenaEval, UnchangedFormulasAreNotCopied) {
  Builder B;
  Term term = B.op(sig::AND, {B.op(sig::ZLEQ, {B.x, B.k(3)}), B.op(sig::ZEQ, {B.x, B.op(sig::ZADD, {B.y, B.k(2)})}), B.op(SymID("search"), {B.x})});
  size_t bytes = B.a.bytes();
  EXPECT_EQ(eval(B.a, term), term);
  EXPECT_EQ(B.a.bytes(), bytes);
  // A nested conjunction is merged, hence rebuilt.
  Term g = B.op(sig::AND, {B.b, B.op(sig::AND, {B.op(sig::ZLEQ, {B.x, B.k(3)}), B.op(sig::ZGEQ, {B.x, B.k(0)})})});
  Term eg = eval(B.a, g);
  EXPECT_EQ(B.a.arity(eg), 3);
}

TEST(ArenaEval, Stage) {
  Builder B;
  Term p = B.op(sig::ZLEQ, {B.x, B.k(1)});
  Term q = B.op(sig::ZLEQ, {B.y, B.k(2)});
  Term r = B.op(sig::ZLEQ, {B.z, B.k(3)});
  B.a.push_root(p);
  B.a.push_root(B.op(sig::AND, {B.t, B.op(sig::ZLEQ, {B.k(1), B.k(2)})}));
  B.a.push_root(B.op(sig::AND, {q, B.op(sig::OR, {r, B.f})}), false);
  eval(B.a);
  ASSERT_EQ(B.a.roots().size(), 3);
  EXPECT_EQ(B.a.roots()[0], p);   // Unchanged roots keep their reference.
  EXPECT_TRUE(B.same(B.a.roots()[1], q));
  EXPECT_TRUE(B.same(B.a.roots()[2], r));
  // A false root makes the formula false; only true roots give an empty conjunction.
  B.a.push_root(B.op(sig::ZEQ, {B.k(1), B.k(2)}));
  eval(B.a);
  ASSERT_EQ(B.a.roots().size(), 1);
  EXPECT_EQ(B.a.roots()[0], B.f);
  B.a.clear_roots();
  B.a.push_root(B.t);
  B.a.push_root(B.op(sig::ZLEQ, {B.k(0), B.k(1)}));
  eval(B.a);
  EXPECT_TRUE(B.a.roots().empty());
}

/* --- negate, normalize, decompositions --- */

TEST(ArenaNegate, Rules) {
  Builder B;
  Term p = B.op(sig::ZLEQ, {B.x, B.k(1)});
  Term q = B.op(sig::ZEQ, {B.y, B.k(2)});
  EXPECT_TRUE(B.same(*negate(B.a, p), B.op(sig::ZGT, {B.x, B.k(1)})));
  EXPECT_TRUE(B.same(*negate(B.a, q), B.op(sig::ZNEQ, {B.y, B.k(2)})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(sig::EQ, {B.b, B.t})), B.op(sig::EQ, {B.b, B.f})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(sig::AND, {p, q})), B.op(sig::OR, {B.op(sig::ZGT, {B.x, B.k(1)}), B.op(sig::ZNEQ, {B.y, B.k(2)})})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(sig::OR, {p, q})), B.op(sig::AND, {B.op(sig::ZGT, {B.x, B.k(1)}), B.op(sig::ZNEQ, {B.y, B.k(2)})})));
  EXPECT_TRUE(B.same(*negate(B.a, B.b), B.op(sig::NOT, {B.b})));
  EXPECT_TRUE(B.same(*negate(B.a, B.op(sig::NOT, {p})), p));
  EXPECT_TRUE(B.same(*negate(B.a, B.t), B.f));
  Term in = B.op(sig::IN, {B.x, B.set({1, 3})});
  EXPECT_TRUE(B.same(*negate(B.a, in), B.op(sig::NOT, {in})));
  EXPECT_FALSE(negate(B.a, B.op(sig::ZADD, {B.x, B.y})).has_value());
  EXPECT_FALSE(negate(B.a, B.op(sig::AND, {p, B.op(sig::XOR, {B.b, B.t})})).has_value());
}

TEST(ArenaNormalize, Rules) {
  Builder B;
  battery::vector<Term> extra;
  EXPECT_TRUE(B.same(normalize(B.a, B.op(sig::NOT, {B.b}), extra), B.op(sig::ZEQ, {B.b, B.k(0)})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(sig::NOT, {B.op(sig::ZLEQ, {B.x, B.k(1)})}), extra), B.op(sig::ZGT, {B.x, B.k(1)})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(sig::ZLEQ, {B.k(3), B.x}), extra), B.op(sig::ZGEQ, {B.x, B.k(3)})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(sig::ZLT, {B.op(sig::ZADD, {B.x, B.k(1)}), B.y}), extra), B.op(sig::ZGT, {B.y, B.op(sig::ZADD, {B.x, B.k(1)})})));
  EXPECT_TRUE(B.same(normalize(B.a, B.op(sig::IN, {B.x, B.set({2, 2})}), extra), B.op(sig::ZEQ, {B.x, B.k(2)})));
  // `not` of a formula without negation stays.
  Term nx = B.op(sig::NOT, {B.op(sig::XOR, {B.b, B.t})});
  EXPECT_TRUE(B.same(normalize(B.a, nx, extra), nx));
  EXPECT_TRUE(extra.empty());
  // The objectives and the extended symbols are collected at the top of conjunctions only.
  Term min = B.op(sig::MINIMIZE, {B.x});
  Term search = B.op(SymID("search"), {B.x});
  Term inner = B.op(SymID("inner"), {});
  normalize(B.a, B.op(sig::AND, {min, B.op(sig::AND, {search}), B.op(sig::OR, {B.b, inner})}), extra);
  ASSERT_EQ(extra.size(), 2);
  EXPECT_EQ(extra[0], min);
  EXPECT_EQ(extra[1], search);
}

TEST(ArenaNormalize, Stage) {
  Builder B;
  Term min = B.op(sig::MINIMIZE, {B.x});
  B.a.push_root(B.op(sig::ZLEQ, {B.k(3), B.x}));
  B.a.push_root(min);
  B.a.push_root(B.op(sig::ZEQ, {B.y, B.k(2)}));
  battery::vector<Term> extra;
  Term unchanged = B.a.roots()[2];
  normalize(B.a, extra);
  ASSERT_EQ(B.a.roots().size(), 3);
  EXPECT_TRUE(B.same(B.a.roots()[0], B.op(sig::ZGEQ, {B.x, B.k(3)})));
  EXPECT_EQ(B.a.roots()[2], unchanged);
  ASSERT_EQ(extra.size(), 1);
  EXPECT_EQ(extra[0], min);
}

TEST(ArenaDecompose, Rules) {
  Builder B;
  EXPECT_TRUE(B.same(decompose_in_constraint(B.a, B.op(sig::IN, {B.x, B.set({1, 3, 5, 5})})),
    B.op(sig::OR, {B.op(sig::AND, {B.op(sig::ZGEQ, {B.x, B.k(1)}), B.op(sig::ZLEQ, {B.x, B.k(3)})}), B.op(sig::ZEQ, {B.x, B.k(5)})})));
  EXPECT_TRUE(B.same(decompose_in_constraint(B.a, B.op(sig::IN, {B.x, B.set({2, 2})})), B.op(sig::ZEQ, {B.x, B.k(2)})));
  EXPECT_TRUE(B.same(decompose_arith_neq_constraint(B.a, B.op(sig::ZNEQ, {B.x, B.y})), B.op(sig::OR, {B.op(sig::ZLT, {B.x, B.y}), B.op(sig::ZGT, {B.x, B.y})})));
  Term p = B.op(sig::ZLEQ, {B.x, B.y});
  EXPECT_EQ(decompose_arith_neq_constraint(B.a, p), p);
  EXPECT_EQ(decompose_in_constraint(B.a, p), p);
  EXPECT_TRUE(B.same(make_v_op_z(B.a, SymID("x"), sig::ZLEQ, 4), B.op(sig::ZLEQ, {B.x, B.k(4)})));
}

/* --- The transformations preserve the meaning of the formulas --- */

TEST(ArenaAlgorithms, SameMeaning) {
  auto assignments = small_assignments();
  RandomFormulas gen(2026);
  for(int i = 0; i < 300; ++i) {
    T term = gen.bool_term(4);
    Arena a;
    Term copy = a.copy_from(ta, term);
    Term e = eval(a, copy);
    EXPECT_TRUE(same_meaning(a, copy, e, assignments)) << "eval";
    battery::vector<Term> extra;
    Term n = normalize(a, copy, extra);
    EXPECT_TRUE(same_meaning(a, copy, n, assignments)) << "normalize";
    auto neg = negate(a, copy);
    if(neg.has_value()) {
      EXPECT_TRUE(same_meaning(a, a.make(sig::NOT, {copy}), *neg, assignments)) << "negate";
    }
    EXPECT_TRUE(same_meaning(a, copy, decompose_in_constraint(a, copy), assignments)) << "decompose_in";
    EXPECT_TRUE(same_meaning(a, copy, decompose_arith_neq_constraint(a, copy), assignments)) << "decompose_neq";
    // The integer terms keep their value.
    T g = gen.int_term(3);
    Term rg = a.copy_from(ta, g);
    EXPECT_TRUE(same_meaning(a, rg, eval(a, rg), assignments, false)) << "eval of an integer term";
  }
}
