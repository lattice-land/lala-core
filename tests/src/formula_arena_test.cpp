// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <limits>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/formula_arena.hpp"

using namespace lala;
using namespace battery;

using F = TFormula<standard_allocator>;
using S = Sort<standard_allocator>;
using Arena = FormulaArena<standard_allocator>;
using T = Term<standard_allocator>;

/* --- Ref --- */

TEST(Ref, InlineIntegers) {
  for(logic_int v : {logic_int(0), logic_int(1), logic_int(-1), logic_int(42), logic_int(-42),
                     logic_int(Ref::MIN_INT), logic_int(Ref::MAX_INT), logic_int(Ref::MIN_INT + 1), logic_int(Ref::MAX_INT - 1)}) {
    ASSERT_TRUE(Ref::fits_inline(v));
    Ref r = Ref::small_int(v);
    EXPECT_TRUE(r.is_small_int());
    EXPECT_FALSE(r.is_node() || r.is_var() || r.is_bool());
    EXPECT_EQ(r.small_int_value(), v);
  }
  EXPECT_FALSE(Ref::fits_inline(logic_int(Ref::MAX_INT) + 1));
  EXPECT_FALSE(Ref::fits_inline(logic_int(Ref::MIN_INT) - 1));
}

TEST(Ref, BooleansVariablesAndDefault) {
  EXPECT_TRUE(Ref::boolean(true).boolean());
  EXPECT_FALSE(Ref::boolean(false).boolean());
  EXPECT_NE(Ref::boolean(true), Ref::boolean(false));
  EXPECT_EQ(Ref(), Ref::boolean(true));
  SymID x("formula_arena_test_x");
  EXPECT_EQ(Ref::var(x).var(), x);
  EXPECT_TRUE(Ref::var(x).is_var());
  // The largest identifier that fits in a reference.
  SymID big = SymID::from_id(static_cast<int>(Ref::MAX_PAYLOAD));
  EXPECT_EQ(Ref::var(big).var(), big);
  // A Boolean, an integer and a variable with the same payload are different references.
  EXPECT_NE(Ref::boolean(true), Ref::small_int(1));
  EXPECT_NE(Ref::small_int(1), Ref::var(SymID::from_id(1)));
}

TEST(Ref, BuiltinSymbols) {
  for(int i = 0; i <= MINIMIZE; ++i) {
    Sig sig = static_cast<Sig>(i);
    EXPECT_TRUE(is_builtin(sym_of(sig)));
    EXPECT_EQ(sig_of(sym_of(sig)), sig);
  }
  // Named symbols never use the identifiers of the built-in symbols, even with the name of one.
  EXPECT_GE(SymID("ZADD").id(), NUM_BUILTIN_SYMBOLS);
  EXPECT_FALSE(is_builtin(SymID("search")));
  EXPECT_FALSE(is_builtin(SymID::fresh()));
  EXPECT_FALSE(is_builtin(SymID()));
}

/* --- Nodes --- */

TEST(FormulaArena, BigIntegers) {
  Arena a;
  for(logic_int v : {logic_int(Ref::MAX_INT) + 1, logic_int(Ref::MIN_INT) - 1,
                     std::numeric_limits<logic_int>::max(), std::numeric_limits<logic_int>::min(), logic_int(1) << 40}) {
    Ref r = a.make_int(v);
    EXPECT_TRUE(r.is_node());
    EXPECT_TRUE(a.is_int(r));
    EXPECT_EQ(a.int_value(r), v);
    EXPECT_EQ(T(a, r).z(), v);
    EXPECT_TRUE(T(a, r).is(T::Z));
  }
  Ref small = a.make_int(7);
  EXPECT_TRUE(small.is_small_int());
  EXPECT_EQ(a.int_value(small), 7);
}

TEST(FormulaArena, Reals) {
  Arena a;
  Ref r = a.make_real(0.1, 0.30000000000000004);
  EXPECT_TRUE(a.is_real(r));
  EXPECT_EQ(battery::get<0>(a.real(r)), 0.1);
  EXPECT_EQ(battery::get<1>(a.real(r)), 0.30000000000000004);
  EXPECT_EQ(a.bytes(), 24);
}

TEST(FormulaArena, Applications) {
  Arena a;
  Ref x = Ref::var(SymID("fa_x"));
  Ref y = Ref::var(SymID("fa_y"));
  Ref sum = a.make(ZADD, {x, y});
  Ref eq = a.make(ZEQ, {x, sum});
  EXPECT_TRUE(a.is_app_of(eq, ZEQ));
  EXPECT_EQ(a.arity(eq), 2);
  EXPECT_EQ(a.child(eq, 0), x);
  EXPECT_EQ(a.child(eq, 1), sum);
  EXPECT_EQ(sig_of(a.op(sum)), ZADD);
  // `x = y + z`-like constraint: two nodes of 16 bytes.
  EXPECT_EQ(a.bytes(), 32);
  // Extended symbols, including nullary ones.
  Ref input_order = a.make(SymID("input_order"), {});
  Ref search = a.make(SymID("search"), {input_order, x, y});
  EXPECT_FALSE(is_builtin(a.op(search)));
  EXPECT_EQ(a.op(search), SymID("search"));
  EXPECT_EQ(a.arity(input_order), 0);
  EXPECT_TRUE(T(a, search).is(T::ESeq));
  EXPECT_TRUE(T(a, eq).is(T::Seq));
}

TEST(FormulaArena, Flattening) {
  Arena a;
  Ref x = Ref::var(SymID("fl_x"));
  Ref y = Ref::var(SymID("fl_y"));
  Ref z = Ref::var(SymID("fl_z"));
  Ref inner = a.make(AND, {y, z});
  Ref f = a.make(AND, {x, inner});
  ASSERT_EQ(a.arity(f), 3);
  EXPECT_EQ(a.child(f, 1), y);
  EXPECT_EQ(a.child(f, 2), z);
  EXPECT_EQ(a.arity(a.make(AND, {x, inner}, false)), 2);
  EXPECT_EQ(a.arity(a.make(OR, {x, inner})), 2);   // Different symbol.
  Ref sub = a.make(ZSUB, {x, y});
  EXPECT_EQ(a.arity(a.make(ZSUB, {sub, z})), 2);    // Not associative.
  Ref ext = a.make(SymID("fl_ext"), {x, y});
  EXPECT_EQ(a.arity(a.make(SymID("fl_ext"), {ext, z})), 2); // Extended symbols are never merged.
}

TEST(FormulaArena, Sets) {
  Arena a;
  Ref s = a.make_set({a.make_int(1), a.make_int(3), a.make_int(5), a.make_int(5)});
  EXPECT_TRUE(a.is_set(s));
  EXPECT_EQ(a.arity(s), 2);
  ASSERT_EQ(a.children(s).size(), 4);
  T t(a, s);
  EXPECT_TRUE(t.is(T::S));
  ASSERT_EQ(t.s().size(), 2);
  EXPECT_EQ(battery::get<0>(t.s()[0]).z(), 1);
  EXPECT_EQ(battery::get<1>(t.s()[0]).z(), 3);
  EXPECT_EQ(battery::get<0>(t.s()[1]).z(), 5);
  // A set of sets, and the empty set.
  Ref empty = a.make_set({});
  Ref ss = a.make_set({empty, s});
  EXPECT_TRUE(a.is_set(a.child(ss, 0)));
  EXPECT_EQ(a.arity(empty), 0);
}

TEST(FormulaArena, Existentials) {
  Arena a;
  SymID x("ex_x");
  for(const S& sort : {S(S::Int), S(S::Bool), S(S::Real), S(S::Set, S(S::Int)), S(S::Set, S(S::Set, S(S::Bool)))}) {
    Ref e = a.make_exists(x, sort);
    EXPECT_TRUE(a.is_exists(e));
    EXPECT_EQ(a.exists_var(e), x);
    EXPECT_TRUE(a.exists_sort(e) == sort);
    EXPECT_EQ(T(a, e).index(), T::E);
  }
  // The deepest sort supported.
  S deep(S::Int);
  for(int i = 1; i < Arena::MAX_SORT_DEPTH; ++i) {
    deep = S(S::Set, std::move(deep));
  }
  EXPECT_TRUE(Arena::fits_sort(deep));
  Ref e = a.make_exists(x, deep);
  EXPECT_TRUE(a.exists_sort(e) == deep);
  EXPECT_FALSE(Arena::fits_sort(S(S::Set, std::move(deep))));
  // An existential takes 8 bytes.
  Arena b;
  b.make_exists(x, S(S::Int));
  EXPECT_EQ(b.bytes(), 8);
}

TEST(FormulaArena, ArityLimit) {
  EXPECT_TRUE(Arena::fits_n(Arena::MAX_N));
  EXPECT_FALSE(Arena::fits_n(size_t(Arena::MAX_N) + 1));
  EXPECT_EQ(Arena::MAX_N, (1u << 29) - 1);
}

#ifndef NDEBUG
TEST(FormulaArenaDeathTest, PreconditionsAreChecked) {
  Arena a;
  Ref search = a.make(SymID("death_search"), {});
  EXPECT_DEATH(T(a, search).sig(), "");
  EXPECT_DEATH(Ref::small_int(logic_int(Ref::MAX_INT) + 1), "");
  S deep(S::Int);
  for(int i = 0; i < Arena::MAX_SORT_DEPTH; ++i) {
    deep = S(S::Set, std::move(deep));
  }
  EXPECT_DEATH(a.make_exists(SymID("death_x"), deep), "");
}
#endif

/* --- In-place edits, roots and memory --- */

TEST(FormulaArena, InPlaceEdits) {
  Arena a;
  Ref x = Ref::var(SymID("ip_x"));
  Ref y = Ref::var(SymID("ip_y"));
  Ref f = a.make(ZLEQ, {x, a.make_int(5)});
  size_t bytes = a.bytes();
  a.children_mut(f)[1] = y;                // A leaf replaced by another leaf.
  a.set_op(f, sym_of(ZLT));
  EXPECT_EQ(sig_of(a.op(f)), ZLT);
  EXPECT_EQ(a.child(f, 1), y);
  Ref g = a.make(ZADD, {x, y});
  a.children_mut(f)[0] = g;                // A leaf replaced by a node.
  EXPECT_EQ(a.child(f, 0), g);
  EXPECT_EQ(a.bytes(), bytes + 16);
}

TEST(FormulaArena, Roots) {
  Arena a;
  EXPECT_TRUE(a.roots().empty());
  EXPECT_EQ(to_tformula(a), F::make_true());
  Ref x = Ref::var(SymID("ro_x"));
  Ref c1 = a.make(ZLEQ, {x, a.make_int(1)});
  Ref c2 = a.make(ZGEQ, {x, a.make_int(0)});
  Ref c3 = a.make(ZNEQ, {x, a.make_int(3)});
  a.push_root(a.make(AND, {c1, a.make(AND, {c2, c3}, false)}, false));
  ASSERT_EQ(a.roots().size(), 3);   // Conjunctions are flattened into roots.
  EXPECT_EQ(a.roots()[0], c1);
  EXPECT_EQ(a.roots()[2], c3);
  a.roots_mut()[1] = c3;
  EXPECT_EQ(a.roots()[1], c3);
  a.push_root(a.make(AND, {c1, c2}), false);
  EXPECT_EQ(a.roots().size(), 4);   // Not flattened on request.
}

TEST(FormulaArena, RefsSurviveGrowth) {
  Arena a;
  Ref x = Ref::var(SymID("gr_x"));
  Ref f = a.make(ZADD, {x, a.make_int(1)});
  for(int i = 0; i < 100000; ++i) {
    a.make(ZMUL, {x, a.make_int(i)});
  }
  EXPECT_TRUE(a.is_app_of(f, ZADD));
  EXPECT_EQ(a.child(f, 0), x);
  EXPECT_EQ(a.int_value(a.child(f, 1)), 1);
}

TEST(FormulaArena, ChildrenOfTheSameArena) {
  // Building a node from the children of another node of the same arena, while the buffer reallocates.
  Arena a;
  battery::vector<Ref> leaves;
  for(int i = 0; i < 100; ++i) {
    leaves.push_back(Ref::var(SymID::fresh()));
  }
  Ref f = a.make(ZADD, battery::span<const Ref>(leaves.data(), leaves.size()));
  a.shrink_to_fit();
  Ref g = a.make(ZMUL, a.children(f));
  ASSERT_EQ(a.arity(g), 100);
  for(int i = 0; i < 100; ++i) {
    EXPECT_EQ(a.child(g, i), leaves[i]);
  }
  a.shrink_to_fit();
  Ref h = a.make(ZADD, {f, g, f});      // Merges `f` twice.
  EXPECT_EQ(a.arity(h), 201);
  a.shrink_to_fit();
  Ref s = a.make_set({a.make_int(1), a.make_int(2)});
  a.shrink_to_fit();
  Ref s2 = a.make_set(a.children(s));
  EXPECT_TRUE(a.equal(s, s2));
}

TEST(FormulaArena, Compact) {
  Arena a;
  Ref x = Ref::var(SymID("cp_x"));
  Ref y = Ref::var(SymID("cp_y"));
  for(int i = 0; i < 10; ++i) {
    a.make(ZADD, {x, a.make_int(i)});   // Garbage.
  }
  Ref shared = a.make(ZMUL, {x, y});
  Ref c1 = a.make(ZLEQ, {shared, a.make_int(1LL << 40)});
  Ref c2 = a.make(ZGEQ, {shared, a.make_real(1.5, 2.5)});
  a.push_root(c1);
  a.push_root(c2);
  a.push_root(a.make_exists(SymID("cp_x"), S(S::Int)));
  a.push_root(a.make_set({a.make_int(1), a.make_int(2)}));
  F before = to_tformula(a);
  size_t bytes_before = a.bytes();
  a.compact();
  EXPECT_LT(a.bytes(), bytes_before);
  EXPECT_EQ(to_tformula(a), before);
  // The shared node is still shared.
  EXPECT_EQ(a.child(a.roots()[0], 0), a.child(a.roots()[1], 0));
  // 2 + 2 + 2 (shared) app nodes of 16 bytes, a big integer (16), a real (24), an existential (8) and a set of one interval (16).
  EXPECT_EQ(a.bytes(), 3 * 16 + 16 + 24 + 8 + 16);
  a.compact(); // Idempotent.
  EXPECT_EQ(to_tformula(a), before);
}

TEST(FormulaArena, ShrinkToFit) {
  Arena a;
  for(int i = 0; i < 1000; ++i) {
    a.push_root(a.make(ZADD, {Ref::var(SymID::fresh()), a.make_int(i)}));
  }
  a.shrink_to_fit();
  EXPECT_EQ(a.capacity_bytes(), a.bytes());
}

/* --- Conversions and terms --- */

namespace {
  F var(const char* name) { return F::make_lvar(SymID(name)); }

  /** A formula with every kind of term. */
  F all_kinds_formula() {
    F::Sequence seq;
    seq.push_back(F::make_exists(SymID("ak_x"), S(S::Int)));
    seq.push_back(F::make_exists(SymID("ak_s"), S(S::Set, S(S::Int))));
    seq.push_back(F::make_binary(var("ak_x"), ZLEQ, F::make_z(Ref::MAX_INT)));
    seq.push_back(F::make_binary(var("ak_x"), ZGEQ, F::make_z(logic_int(Ref::MIN_INT) - 1)));
    seq.push_back(F::make_binary(var("ak_x"), IN, F::make_set(logic_set<F>({
      battery::make_tuple(F::make_z(1), F::make_z(3)), battery::make_tuple(F::make_z(7), F::make_z(7))}))));
    seq.push_back(F::make_binary(F::make_unary(INT2REAL, var("ak_x")), RLEQ, F::make_real(1.25, 1.5)));
    seq.push_back(F::make_binary(var("ak_b"), EQUIV, F::make_binary(F::make_bool(true), OR, F::make_unary(NOT, var("ak_c")))));
    seq.push_back(F::make_nary(ZADD, F::Sequence({var("ak_x"), F::make_z(-5), F::make_binary(var("ak_x"), ZMUL, var("ak_y"))}), false));
    seq.push_back(F::make_nary("search", F::Sequence({F::make_nary("input_order", F::Sequence()), F::make_nary("indomain_min", F::Sequence()), var("ak_x")})));
    seq.push_back(F::make_unary(MINIMIZE, var("ak_x")));
    seq.push_back(F::make_binary(var("ak_s"), SUBSETEQ, F::make_set(logic_set<F>())));
    return F::make_nary(AND, std::move(seq), false);
  }

  /** The accessors of `t` and `f` agree, recursively. */
  void expect_same(const T& t, const F& f) {
    ASSERT_EQ(t.index(), f.index());
    EXPECT_EQ(t.is_true(), f.is_true());
    EXPECT_EQ(t.is_false(), f.is_false());
    EXPECT_EQ(t.is_constant(), f.is_constant());
    EXPECT_EQ(t.is_variable(), f.is_variable());
    EXPECT_EQ(t.is_unary(), f.is_unary());
    EXPECT_EQ(t.is_binary(), f.is_binary());
    switch(f.index()) {
      case F::B: EXPECT_EQ(t.b(), f.b()); break;
      case F::Z: EXPECT_EQ(t.z(), f.z()); EXPECT_EQ(t.to_z(), f.to_z()); break;
      case F::R: EXPECT_EQ(t.r(), f.r()); break;
      case F::LV: EXPECT_EQ(t.lv(), f.lv()); break;
      case F::E: {
        EXPECT_EQ(battery::get<0>(t.exists()), battery::get<0>(f.exists()));
        EXPECT_TRUE(battery::get<1>(t.exists()) == battery::get<1>(f.exists()));
        break;
      }
      case F::S: {
        ASSERT_EQ(t.s().size(), f.s().size());
        for(int i = 0; i < f.s().size(); ++i) {
          expect_same(battery::get<0>(t.s()[i]), battery::get<0>(f.s()[i]));
          expect_same(battery::get<1>(t.s()[i]), battery::get<1>(f.s()[i]));
        }
        break;
      }
      case F::Seq: {
        EXPECT_EQ(t.sig(), f.sig());
        EXPECT_EQ(t.is_logical(), f.is_logical());
        EXPECT_EQ(t.is_predicate(), f.is_predicate());
        EXPECT_EQ(t.is_comparison(), f.is_comparison());
        ASSERT_EQ(t.seq().size(), f.seq().size());
        for(int i = 0; i < f.seq().size(); ++i) {
          expect_same(t.seq(i), f.seq(i));
          expect_same(t.seq()[i], f.seq(i));
        }
        break;
      }
      case F::ESeq: {
        EXPECT_EQ(t.esig().str(), std::string(f.esig().data()));
        ASSERT_EQ(t.eseq().size(), f.eseq().size());
        for(int i = 0; i < f.eseq().size(); ++i) {
          expect_same(t.eseq(i), f.eseq(i));
        }
        break;
      }
    }
  }
}

TEST(FormulaArena, RoundTripFromTFormula) {
  F f = all_kinds_formula();
  Arena a;
  Ref r = from_tformula(f, a);
  EXPECT_EQ(to_tformula(a, r), f);
  roots_from_tformula(f, a);
  EXPECT_EQ(a.roots().size(), f.seq().size());
  EXPECT_EQ(to_tformula(a), f);
  // A formula which is not a conjunction is a single root.
  F g = F::make_binary(var("ak_x"), ZLEQ, F::make_z(3));
  Arena b;
  roots_from_tformula(g, b);
  EXPECT_EQ(b.roots().size(), 1);
  EXPECT_EQ(to_tformula(b), g);
}

TEST(FormulaArena, TermAgreesWithTFormula) {
  F f = all_kinds_formula();
  Arena a;
  Ref r = from_tformula(f, a);
  expect_same(T(a, r), f);
}

TEST(FormulaArena, StructuralEquality) {
  F f = all_kinds_formula();
  Arena a, b;
  Ref ra = from_tformula(f, a);
  b.make(ZADD, {Ref::var(SymID("eq_garbage")), Ref::small_int(1)}); // Different offsets in `b`.
  Ref rb = from_tformula(f, b);
  EXPECT_TRUE(a.equal(ra, b, rb));
  EXPECT_TRUE(T(a, ra) == T(b, rb));
  Ref other = from_tformula(F::make_binary(var("ak_x"), ZLEQ, F::make_z(3)), b);
  EXPECT_FALSE(a.equal(ra, b, other));
  EXPECT_TRUE(T(a, ra) != T(b, other));
}

TEST(FormulaArena, PrintsAsTFormula) {
  F f = all_kinds_formula();
  Arena a;
  Ref r = from_tformula(f, a);
  testing::internal::CaptureStdout();
  f.print();
  std::string expected = testing::internal::GetCapturedStdout();
  testing::internal::CaptureStdout();
  a.print(r, true);
  std::string actual = testing::internal::GetCapturedStdout();
  EXPECT_EQ(actual, expected);
}
