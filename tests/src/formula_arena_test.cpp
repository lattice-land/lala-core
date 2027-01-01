// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include <limits>
#include "battery/allocator.hpp"
#include "lala/logic/logic.hpp"
#include "lala/logic/ast.hpp"
#include "builders.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
  /** `a` and `b` have the same roots (structurally). */
  ::testing::AssertionResult same_roots(const Arena& a, const Arena& b) {
    if(a.roots().size() != b.roots().size()) {
      return ::testing::AssertionFailure() << a.roots().size() << " roots instead of " << b.roots().size();
    }
    for(size_t i = 0; i < a.roots().size(); ++i) {
      if(!a.equal(a.roots()[i], b, b.roots()[i])) {
        return ::testing::AssertionFailure() << "root " << i << " differs";
      }
    }
    return ::testing::AssertionSuccess();
  }
}

/* --- Term --- */

TEST(Term, InlineIntegers) {
  for(logic_int v : {logic_int(0), logic_int(1), logic_int(-1), logic_int(42), logic_int(-42),
                     logic_int(Term::MIN_INT), logic_int(Term::MAX_INT), logic_int(Term::MIN_INT + 1), logic_int(Term::MAX_INT - 1)}) {
    ASSERT_TRUE(Term::fits_inline(v));
    Term term = Term::small_int(v);
    EXPECT_TRUE(term.is_small_int());
    EXPECT_FALSE(term.is_block() || term.is_var() || term.is_bool());
    EXPECT_EQ(term.small_int_value(), v);
  }
  EXPECT_FALSE(Term::fits_inline(logic_int(Term::MAX_INT) + 1));
  EXPECT_FALSE(Term::fits_inline(logic_int(Term::MIN_INT) - 1));
}

TEST(Term, BooleansVariablesAndDefault) {
  EXPECT_TRUE(Term::boolean(true).boolean());
  EXPECT_FALSE(Term::boolean(false).boolean());
  EXPECT_NE(Term::boolean(true), Term::boolean(false));
  EXPECT_EQ(Term(), Term::boolean(true));
  SymID x("formula_arena_test_x");
  EXPECT_EQ(Term::var(x).var(), x);
  EXPECT_TRUE(Term::var(x).is_var());
  // The largest identifier that fits in a `Term`.
  SymID big = SymID::from_id(static_cast<int>(Term::MAX_PAYLOAD));
  EXPECT_EQ(Term::var(big).var(), big);
  // A Boolean, an integer and a variable with the same payload are different terms.
  EXPECT_NE(Term::boolean(true), Term::small_int(1));
  EXPECT_NE(Term::small_int(1), Term::var(SymID::from_id(1)));
}

/** Every reference holds the kind of its term: 3 bits of kind and 29 bits of payload. */
TEST(Term, Kinds) {
  EXPECT_EQ(Term::MAX_INT, (1 << 28) - 1);
  EXPECT_EQ(Term::MIN_INT, -(1 << 28));
  EXPECT_EQ(Term::MAX_PAYLOAD, (1u << 29) - 1);
  EXPECT_EQ(Term::boolean(true).kind(), TermKind::BOOL);
  EXPECT_EQ(Term::small_int(-3).kind(), TermKind::INT);
  EXPECT_EQ(Term::var(SymID("kinds_x")).kind(), TermKind::VAR);
  Arena a;
  Term x = Term::var(SymID("kinds_x"));
  EXPECT_EQ(a.make_int(Term::MAX_INT).kind(), TermKind::INT);
  EXPECT_EQ(a.make_int(logic_int(1) << 28).kind(), TermKind::BIG_INT);
  EXPECT_EQ(a.make_int(logic_int(Term::MIN_INT) - 1).kind(), TermKind::BIG_INT);
  EXPECT_EQ(a.make_real(1.0, 2.0).kind(), TermKind::REAL);
  EXPECT_EQ(a.make_set({Term::small_int(1), Term::small_int(2)}).kind(), TermKind::SET);
  EXPECT_EQ(a.make_exists(SymID("kinds_x"), S(S::Int)).kind(), TermKind::EXISTS);
  EXPECT_EQ(a.make(sig::ZADD, {x, x}).kind(), TermKind::APP);
  for(Term term : {Term::boolean(false), Term::small_int(0), x}) {
    EXPECT_FALSE(term.is_block());
  }
  for(TermKind k : {TermKind::BIG_INT, TermKind::REAL, TermKind::SET, TermKind::EXISTS, TermKind::APP}) {
    // The offset is stored in 8-byte units: an arena of up to 4 GiB is addressable (checked on the encoding, without allocating).
    Term beyond_2gib = Term::block(k, size_t(1) << 29);
    EXPECT_TRUE(beyond_2gib.is_block());
    EXPECT_EQ(beyond_2gib.kind(), k);
    EXPECT_EQ(beyond_2gib.offset(), size_t(1) << 29);
    EXPECT_EQ(Term::block(k, Term::MAX_OFFSET).offset(), Term::MAX_OFFSET);
  }
  EXPECT_EQ((Term::MAX_OFFSET + 2) * sizeof(Term), size_t(1) << 32);
}

TEST(Term, BuiltinSymbols) {
  // The built-in symbols are the identifiers 0..NUM_BUILTIN_SYMBOLS-1, in the order of their declaration.
  EXPECT_EQ(sig::ZNEG.id(), 0);
  EXPECT_EQ(sig::MINIMIZE.id(), NUM_BUILTIN_SYMBOLS - 1);
  for(int i = 0; i < NUM_BUILTIN_SYMBOLS; ++i) {
    EXPECT_TRUE(is_builtin(SymID::from_id(i)));
  }
  // A switch on a symbol takes the constants of `sig` as labels.
  auto name = [](SymID op) {
    switch(op) {
      case sig::ZADD: return "zadd";
      case sig::AND: return "and";
      default: return "other";
    }
  };
  EXPECT_STREQ(name(sig::ZADD), "zadd");
  EXPECT_STREQ(name(sig::AND), "and");
  EXPECT_STREQ(name(sig::OR), "other");
  EXPECT_STREQ(name(SymID("search")), "other");
  // Named symbols never use the identifiers of the built-in symbols, even with the name of one.
  EXPECT_GE(SymID("ZADD").id(), NUM_BUILTIN_SYMBOLS);
  EXPECT_FALSE(is_builtin(SymID("search")));
  EXPECT_FALSE(is_builtin(SymID::fresh()));
  EXPECT_FALSE(is_builtin(SymID()));
}

/* --- Nodes --- */

TEST(FormulaArena, BigIntegers) {
  Arena a;
  for(logic_int v : {logic_int(Term::MAX_INT) + 1, logic_int(Term::MIN_INT) - 1,
                     std::numeric_limits<logic_int>::max(), std::numeric_limits<logic_int>::min(), logic_int(1) << 40}) {
    Term term = a.make_int(v);
    EXPECT_TRUE(term.is_block());
    EXPECT_TRUE(a.is_int(term));
    EXPECT_EQ(a.int_value(term), v);
    EXPECT_EQ(term.kind(), TermKind::BIG_INT);
  }
  Term small = a.make_int(7);
  EXPECT_TRUE(small.is_small_int());
  EXPECT_EQ(a.int_value(small), 7);
}

/** Blocks start on an 8-byte boundary: an application with an odd number of children is followed by one padding word. */
TEST(FormulaArena, Padding) {
  Arena a;
  Term x = Term::var(SymID("pad_x"));
  Term neg = a.make(sig::NOT, {x});
  EXPECT_EQ(a.bytes(), 16);                 // 2 + 1 words, padded to 4.
  Term sum = a.make(sig::ZADD, {x, x, x}, false);
  EXPECT_EQ(a.bytes(), 16 + 24);            // 2 + 3 words, padded to 6.
  Term eq = a.make(sig::ZEQ, {neg, sum});
  EXPECT_EQ(a.bytes(), 16 + 24 + 16);       // 2 + 2 words, no padding.
  for(Term term : {neg, sum, eq}) {
    EXPECT_EQ(term.offset() % 2, 0);
  }
  EXPECT_EQ(a.arity(neg), 1);
  EXPECT_EQ(a.arity(sum), 3);
  EXPECT_EQ(a.child(eq, 1), sum);
  // `compact` moves the padding with its block.
  a.push_root(eq);
  Arena before = a;
  a.compact();
  EXPECT_EQ(a.bytes(), 16 + 24 + 16);
  EXPECT_TRUE(same_roots(a, before));
}

/** Reading a term through the arena: the variadic `child`, the intervals of a set, and the accessors on the kind and the value of a term. */
TEST(FormulaArena, Navigation) {
  Arena a;
  Term x = Term::var(SymID("nav_x"));
  Term y = Term::var(SymID("nav_y"));
  Term big = a.make_int(logic_int(1) << 40);
  Term set = a.make_set({Term::small_int(1), Term::small_int(3), big, big});
  // (x + y * 3 <= 7) /\ (x in {1..3, 2^40})
  Term le = a.make(sig::ZLEQ, {a.make(sig::ZADD, {x, a.make(sig::ZMUL, {y, Term::small_int(3)})}), Term::small_int(7)});
  Term term = a.make(sig::AND, {le, a.make(sig::IN, {x, set})});
  EXPECT_EQ(a.child(term, 0), le);
  EXPECT_EQ(a.child(term, 0, 0, 0), x);
  EXPECT_EQ(a.child(term, 0, 0, 1, 1), Term::small_int(3));
  EXPECT_EQ(a.child(term, 0, 0, 1), a.child(a.child(a.child(term, 0), 0), 1));
  EXPECT_EQ(a.child(term, 1, 1), set);
  // The intervals of a set.
  SetIntervals itvs = a.set_intervals(set);
  ASSERT_EQ(itvs.size(), 2);
  EXPECT_FALSE(itvs.empty());
  EXPECT_EQ(battery::get<0>(itvs[0]), Term::small_int(1));
  EXPECT_EQ(battery::get<1>(itvs[0]), Term::small_int(3));
  EXPECT_EQ(a.int_value(battery::get<0>(itvs[1])), logic_int(1) << 40);
  EXPECT_TRUE(a.set_intervals(a.make_set(battery::span<const Term>())).empty());
  // Applications.
  EXPECT_TRUE(a.is_builtin(le));
  EXPECT_TRUE(a.is_binary(le));
  EXPECT_FALSE(a.is_unary(le));
  EXPECT_TRUE(a.is_unary(a.make(sig::NOT, {x})));
  Term search = a.make(SymID("search"), {x, y});
  EXPECT_FALSE(a.is_builtin(search));
  EXPECT_FALSE(a.is_binary(search));
  EXPECT_FALSE(a.is_builtin(x));
  // Constants and truth values.
  for(Term c : {Term::boolean(true), Term::small_int(0), big, set, a.make_real(1.0, 1.0)}) {
    EXPECT_TRUE(a.is_constant(c));
  }
  EXPECT_FALSE(a.is_constant(x));
  EXPECT_FALSE(a.is_constant(le));
  EXPECT_TRUE(a.is_true(Term::boolean(true)));
  EXPECT_TRUE(a.is_true(Term::small_int(-2)));
  EXPECT_TRUE(a.is_true(big));
  EXPECT_TRUE(a.is_false(Term::boolean(false)));
  EXPECT_TRUE(a.is_false(Term::small_int(0)));
  EXPECT_FALSE(a.is_true(x) || a.is_false(x));
  EXPECT_EQ(a.to_z(Term::boolean(true)), 1);
  EXPECT_EQ(a.to_z(Term::boolean(false)), 0);
  EXPECT_EQ(a.to_z(big), logic_int(1) << 40);
  // Existentials and sorts.
  Term e = a.make_exists(SymID("nav_s"), S(S::Set, S(S::Int)));
  Arena::Existential ex = a.exists(e);
  EXPECT_EQ(battery::get<0>(ex), SymID("nav_s"));
  EXPECT_EQ(battery::get<1>(ex), S(S::Set, S(S::Int)));
  EXPECT_EQ(*a.sort(e), S(S::Set, S(S::Int)));
  EXPECT_EQ(*a.sort(set), S(S::Set, S(S::Int)));
  EXPECT_EQ(*a.sort(le), S(S::Bool));
  EXPECT_EQ(*a.sort(a.child(term, 0, 0)), S(S::Int));
  EXPECT_FALSE(a.sort(x).has_value());
  EXPECT_FALSE(a.sort(search).has_value());
}

TEST(FormulaArena, Reals) {
  Arena a;
  Term term = a.make_real(0.1, 0.30000000000000004);
  EXPECT_TRUE(a.is_real(term));
  EXPECT_EQ(battery::get<0>(a.real(term)), 0.1);
  EXPECT_EQ(battery::get<1>(a.real(term)), 0.30000000000000004);
  EXPECT_EQ(a.bytes(), 24);
}

TEST(FormulaArena, Applications) {
  Arena a;
  Term x = Term::var(SymID("fa_x"));
  Term y = Term::var(SymID("fa_y"));
  Term sum = a.make(sig::ZADD, {x, y});
  Term eq = a.make(sig::ZEQ, {x, sum});
  EXPECT_TRUE(a.is_app_of(eq, sig::ZEQ));
  EXPECT_EQ(a.arity(eq), 2);
  EXPECT_EQ(a.child(eq, 0), x);
  EXPECT_EQ(a.child(eq, 1), sum);
  EXPECT_EQ(a.op(sum), sig::ZADD);
  // `x = y + z`-like constraint: two blocks of 16 bytes.
  EXPECT_EQ(a.bytes(), 32);
  // Extended symbols, including nullary ones.
  Term input_order = a.make(SymID("input_order"), {});
  Term search = a.make(SymID("search"), {input_order, x, y});
  EXPECT_FALSE(is_builtin(a.op(search)));
  EXPECT_EQ(a.op(search), SymID("search"));
  EXPECT_EQ(a.arity(input_order), 0);
  // Built-in and extended symbols are both applications.
  EXPECT_TRUE(a.is_app(search));
  EXPECT_FALSE(a.is_builtin(search));
  EXPECT_TRUE(a.is_app(eq));
  EXPECT_TRUE(a.is_builtin(eq));
}

TEST(FormulaArena, Flattening) {
  Arena a;
  Term x = Term::var(SymID("fl_x"));
  Term y = Term::var(SymID("fl_y"));
  Term z = Term::var(SymID("fl_z"));
  Term inner = a.make(sig::AND, {y, z});
  Term term = a.make(sig::AND, {x, inner});
  ASSERT_EQ(a.arity(term), 3);
  EXPECT_EQ(a.child(term, 1), y);
  EXPECT_EQ(a.child(term, 2), z);
  EXPECT_EQ(a.arity(a.make(sig::AND, {x, inner}, false)), 2);
  EXPECT_EQ(a.arity(a.make(sig::OR, {x, inner})), 2);   // Different symbol.
  Term sub = a.make(sig::ZSUB, {x, y});
  EXPECT_EQ(a.arity(a.make(sig::ZSUB, {sub, z})), 2);    // Not associative.
  Term ext = a.make(SymID("fl_ext"), {x, y});
  EXPECT_EQ(a.arity(a.make(SymID("fl_ext"), {ext, z})), 2); // Extended symbols are never merged.
}

TEST(FormulaArena, Sets) {
  Arena a;
  Term s = a.make_set({a.make_int(1), a.make_int(3), a.make_int(5), a.make_int(5)});
  EXPECT_TRUE(a.is_set(s));
  EXPECT_EQ(a.arity(s), 2);
  ASSERT_EQ(a.children(s).size(), 4);
  SetIntervals itvs = a.set_intervals(s);
  ASSERT_EQ(itvs.size(), 2);
  EXPECT_EQ(a.int_value(battery::get<0>(itvs[0])), 1);
  EXPECT_EQ(a.int_value(battery::get<1>(itvs[0])), 3);
  EXPECT_EQ(a.int_value(battery::get<0>(itvs[1])), 5);
  // A set of sets, and the empty set.
  Term empty = a.make_set({});
  Term ss = a.make_set({empty, s});
  EXPECT_TRUE(a.is_set(a.child(ss, 0)));
  EXPECT_EQ(a.arity(empty), 0);
}

TEST(FormulaArena, Existentials) {
  Arena a;
  SymID x("ex_x");
  for(const S& sort : {S(S::Int), S(S::Bool), S(S::Real), S(S::Set, S(S::Int)), S(S::Set, S(S::Set, S(S::Bool)))}) {
    Term e = a.make_exists(x, sort);
    EXPECT_TRUE(a.is_exists(e));
    EXPECT_EQ(a.exists_var(e), x);
    EXPECT_TRUE(a.exists_sort(e) == sort);
    EXPECT_EQ(e.kind(), TermKind::EXISTS);
  }
  // The deepest sort supported.
  S deep(S::Int);
  for(int i = 1; i < Arena::MAX_SORT_DEPTH; ++i) {
    deep = S(S::Set, std::move(deep));
  }
  EXPECT_TRUE(Arena::fits_sort(deep));
  Term e = a.make_exists(x, deep);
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
  Term search = a.make(SymID("death_search"), {});
  // An extended symbol has a `SymID`, but no built-in notation.
  EXPECT_DEATH(string_of_sig(a.op(search)), "");
  EXPECT_DEATH(Term::small_int(logic_int(Term::MAX_INT) + 1), "");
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
  Term x = Term::var(SymID("ip_x"));
  Term y = Term::var(SymID("ip_y"));
  Term term = a.make(sig::ZLEQ, {x, a.make_int(5)});
  size_t bytes = a.bytes();
  a.children_mut(term)[1] = y;                // An immediate term replaced by another one.
  a.set_op(term, sig::ZLT);
  EXPECT_EQ(a.op(term), sig::ZLT);
  EXPECT_EQ(a.child(term, 1), y);
  Term g = a.make(sig::ZADD, {x, y});
  a.children_mut(term)[0] = g;                // An immediate term replaced by a block.
  EXPECT_EQ(a.child(term, 0), g);
  EXPECT_EQ(a.bytes(), bytes + 16);
}

TEST(FormulaArena, Roots) {
  Arena a;
  EXPECT_TRUE(a.roots().empty());
  Term x = Term::var(SymID("ro_x"));
  Term c1 = a.make(sig::ZLEQ, {x, a.make_int(1)});
  Term c2 = a.make(sig::ZGEQ, {x, a.make_int(0)});
  Term c3 = a.make(sig::ZNEQ, {x, a.make_int(3)});
  a.push_root(a.make(sig::AND, {c1, a.make(sig::AND, {c2, c3}, false)}, false));
  ASSERT_EQ(a.roots().size(), 3);   // Conjunctions are flattened into roots.
  EXPECT_EQ(a.roots()[0], c1);
  EXPECT_EQ(a.roots()[2], c3);
  a.roots_mut()[1] = c3;
  EXPECT_EQ(a.roots()[1], c3);
  a.push_root(a.make(sig::AND, {c1, c2}), false);
  EXPECT_EQ(a.roots().size(), 4);   // Not flattened on request.
}

TEST(FormulaArena, TermsSurviveGrowth) {
  Arena a;
  Term x = Term::var(SymID("gr_x"));
  Term term = a.make(sig::ZADD, {x, a.make_int(1)});
  for(int i = 0; i < 100000; ++i) {
    a.make(sig::ZMUL, {x, a.make_int(i)});
  }
  EXPECT_TRUE(a.is_app_of(term, sig::ZADD));
  EXPECT_EQ(a.child(term, 0), x);
  EXPECT_EQ(a.int_value(a.child(term, 1)), 1);
}

TEST(FormulaArena, ChildrenOfTheSameArena) {
  // Building an application from the children of another application of the same arena, while the buffer reallocates.
  Arena a;
  battery::vector<Term> leaves;
  for(int i = 0; i < 100; ++i) {
    leaves.push_back(Term::var(SymID::fresh()));
  }
  Term term = a.make(sig::ZADD, battery::span<const Term>(leaves.data(), leaves.size()));
  a.shrink_to_fit();
  Term g = a.make(sig::ZMUL, a.children(term));
  ASSERT_EQ(a.arity(g), 100);
  for(int i = 0; i < 100; ++i) {
    EXPECT_EQ(a.child(g, i), leaves[i]);
  }
  a.shrink_to_fit();
  Term h = a.make(sig::ZADD, {term, g, term});      // Merges `term` twice.
  EXPECT_EQ(a.arity(h), 201);
  a.shrink_to_fit();
  Term s = a.make_set({a.make_int(1), a.make_int(2)});
  a.shrink_to_fit();
  Term s2 = a.make_set(a.children(s));
  EXPECT_TRUE(a.equal(s, s2));
}

TEST(FormulaArena, Compact) {
  Arena a;
  Term x = Term::var(SymID("cp_x"));
  Term y = Term::var(SymID("cp_y"));
  for(int i = 0; i < 10; ++i) {
    a.make(sig::ZADD, {x, a.make_int(i)});   // Garbage.
  }
  Term shared = a.make(sig::ZMUL, {x, y});
  Term c1 = a.make(sig::ZLEQ, {shared, a.make_int(1LL << 40)});
  Term c2 = a.make(sig::ZGEQ, {shared, a.make_real(1.5, 2.5)});
  a.push_root(c1);
  a.push_root(c2);
  a.push_root(a.make_exists(SymID("cp_x"), S(S::Int)));
  a.push_root(a.make_set({a.make_int(1), a.make_int(2)}));
  Arena before = a;
  size_t bytes_before = a.bytes();
  a.compact();
  EXPECT_LT(a.bytes(), bytes_before);
  EXPECT_TRUE(same_roots(a, before));
  // The shared block is still shared.
  EXPECT_EQ(a.child(a.roots()[0], 0), a.child(a.roots()[1], 0));
  // 2 + 2 + 2 (shared) application blocks of 16 bytes, a big integer (16), a real (24), an existential (8) and a set of one interval (16).
  EXPECT_EQ(a.bytes(), 3 * 16 + 16 + 24 + 8 + 16);
  a.compact(); // Idempotent.
  EXPECT_TRUE(same_roots(a, before));
}

TEST(FormulaArena, ShrinkToFit) {
  Arena a;
  for(int i = 0; i < 1000; ++i) {
    a.push_root(a.make(sig::ZADD, {Term::var(SymID::fresh()), a.make_int(i)}));
  }
  a.shrink_to_fit();
  EXPECT_EQ(a.capacity_bytes(), a.bytes());
}

/* --- Terms --- */

namespace {
  /** A formula with every kind of term. */
  T all_kinds_formula() {
    return app(sig::AND, {
      exists("ak_x", S::Int),
      exists(SymID("ak_s"), S(S::Set, S(S::Int))),
      binary(var("ak_x"), sig::ZLEQ, z(Term::MAX_INT)),
      binary(var("ak_x"), sig::ZGEQ, z(logic_int(Term::MIN_INT) - 1)),
      binary(var("ak_x"), sig::IN, set_of({z(1), z(3), z(7), z(7)})),
      binary(unary(sig::INT2REAL, var("ak_x")), sig::RLEQ, real(1.25, 1.5)),
      binary(var("ak_b"), sig::EQUIV, binary(boolean(true), sig::OR, unary(sig::NOT, var("ak_c")))),
      app(sig::ZADD, {var("ak_x"), z(-5), binary(var("ak_x"), sig::ZMUL, var("ak_y"))}, false),
      app("search", {app("input_order", {}), app("indomain_min", {}), var("ak_x")}),
      unary(sig::MINIMIZE, var("ak_x")),
      binary(var("ak_s"), sig::SUBSETEQ, empty_set())
    }, false);
  }
}

TEST(Term, Accessors) {
  T term = all_kinds_formula();
  ASSERT_TRUE(ta.is_app(term));
  EXPECT_EQ(ta.op(term), sig::AND);
  EXPECT_TRUE(is_logical(ta, term));
  ASSERT_EQ(ta.arity(term), 11);
  ASSERT_EQ(ta.children(term).size(), 11);
  // Existentials.
  T ex = ta.child(term, 0);
  ASSERT_TRUE(ta.is_exists(ex));
  EXPECT_EQ(battery::get<0>(ta.exists(ex)), SymID("ak_x"));
  EXPECT_TRUE(battery::get<1>(ta.exists(ex)).is_int());
  EXPECT_TRUE(*ta.sort(ta.child(term, 1)) == S(S::Set, S(S::Int)));
  // Comparison with a variable and an inline integer.
  T le = ta.child(term, 2);
  EXPECT_TRUE(ta.is_binary(le));
  EXPECT_FALSE(ta.is_unary(le));
  EXPECT_TRUE(is_arithmetic_comparison(ta, le));
  EXPECT_TRUE(is_predicate(ta, le));
  EXPECT_FALSE(is_logical(ta, le));
  EXPECT_TRUE(ta.child(le, 0).is_var());
  EXPECT_EQ(ta.child(le, 0).var(), SymID("ak_x"));
  ASSERT_TRUE(ta.is_int(ta.child(le, 1)));
  EXPECT_EQ(ta.int_value(ta.child(le, 1)), Term::MAX_INT);
  EXPECT_EQ(ta.to_z(ta.child(le, 1)), Term::MAX_INT);
  EXPECT_TRUE(ta.is_constant(ta.child(le, 1)));
  // A big integer.
  EXPECT_EQ(ta.int_value(ta.child(term, 3, 1)), logic_int(Term::MIN_INT) - 1);
  // A set of intervals.
  T set = ta.child(term, 4, 1);
  ASSERT_TRUE(ta.is_set(set));
  ASSERT_EQ(ta.set_intervals(set).size(), 2);
  EXPECT_EQ(ta.int_value(battery::get<0>(ta.set_intervals(set)[0])), 1);
  EXPECT_EQ(ta.int_value(battery::get<1>(ta.set_intervals(set)[0])), 3);
  EXPECT_EQ(ta.int_value(battery::get<0>(ta.set_intervals(set)[1])), 7);
  EXPECT_TRUE(ta.is_constant(set));
  // A conversion and a real number.
  T rle = ta.child(term, 5);
  EXPECT_TRUE(ta.is_unary(ta.child(rle, 0)));
  EXPECT_EQ(ta.op(ta.child(rle, 0)), sig::INT2REAL);
  ASSERT_TRUE(ta.is_real(ta.child(rle, 1)));
  EXPECT_EQ(battery::get<0>(ta.real(ta.child(rle, 1))), 1.25);
  EXPECT_EQ(battery::get<1>(ta.real(ta.child(rle, 1))), 1.5);
  // Booleans and logical connectors.
  T eqv = ta.child(term, 6);
  ASSERT_TRUE(ta.child(eqv, 1, 0).is_bool());
  EXPECT_TRUE(ta.child(eqv, 1, 0).boolean());
  EXPECT_TRUE(ta.is_true(ta.child(eqv, 1, 0)));
  EXPECT_FALSE(ta.is_false(ta.child(eqv, 1, 0)));
  EXPECT_EQ(ta.op(ta.child(eqv, 1, 1)), sig::NOT);
  EXPECT_TRUE(is_logical(ta, ta.child(eqv, 1)));
  // An n-ary application.
  T add = ta.child(term, 7);
  ASSERT_EQ(ta.arity(add), 3);
  EXPECT_EQ(ta.int_value(ta.children(add)[1]), -5);
  EXPECT_EQ(ta.op(ta.child(add, 2)), sig::ZMUL);
  // Extended symbols.
  T search = ta.child(term, 8);
  ASSERT_TRUE(ta.is_app(search));
  EXPECT_FALSE(ta.is_builtin(search));
  EXPECT_EQ(ta.op(search).str(), "search");
  ASSERT_EQ(ta.children(search).size(), 3);
  EXPECT_TRUE(ta.is_app(ta.child(search, 0)));
  EXPECT_FALSE(ta.is_builtin(ta.child(search, 0)));
  EXPECT_EQ(ta.arity(ta.child(search, 0)), 0);
  EXPECT_TRUE(ta.child(search, 2).is_var());
  // Unary predicate and the empty set.
  EXPECT_TRUE(ta.is_unary(ta.child(term, 9)));
  EXPECT_EQ(ta.op(ta.child(term, 9)), sig::MINIMIZE);
  ASSERT_TRUE(ta.is_set(ta.child(term, 10, 1)));
  EXPECT_EQ(ta.set_intervals(ta.child(term, 10, 1)).size(), 0);
}

/** An extended symbol is an application like a built-in one, whose symbol is none of the constants of `sig`, and on which the predicates of the signature are false. */
TEST(Term, ExtendedSymbols) {
  T foo = app("foo", {var("x"), z(3)});
  ASSERT_TRUE(ta.is_app(foo));
  EXPECT_FALSE(ta.is_builtin(foo));
  EXPECT_EQ(ta.op(foo).str(), "foo");
  EXPECT_FALSE(is_builtin(ta.op(foo)));
  for(int i = 0; i < NUM_BUILTIN_SYMBOLS; ++i) {
    EXPECT_NE(ta.op(foo), SymID::from_id(i));
  }
  // Two arguments, but not a built-in operation.
  EXPECT_EQ(ta.arity(foo), 2);
  EXPECT_FALSE(ta.is_binary(foo));
  EXPECT_FALSE(ta.is_unary(app("foo", {var("x")})));
  // Its sort is unknown, even when the sort of an argument is known.
  EXPECT_FALSE(ta.sort(foo).has_value());
  // The predicates of the signature are false on it.
  SymID s = ta.op(foo);
  EXPECT_FALSE(is_logical(s));
  EXPECT_FALSE(is_predicate(s));
  EXPECT_FALSE(is_associative(s));
  EXPECT_FALSE(is_commutative(s));
  EXPECT_FALSE(is_z_arith(s) || is_r_arith(s) || is_conversion(s));
  EXPECT_FALSE(is_division(s) || is_modulo(s));
  EXPECT_FALSE(is_arithmetic_comparison(s) || is_polymorphic_comparison(s));
  EXPECT_FALSE(result_sort_of<standard_allocator>(s).has_value());
  EXPECT_FALSE(is_logical(ta, foo));
  EXPECT_FALSE(is_predicate(ta, foo));
  EXPECT_FALSE(is_arithmetic_comparison(ta, foo));
}

TEST(FormulaArena, StructuralEquality) {
  T term = all_kinds_formula();
  Arena a, b;
  Term ra = a.copy_from(ta, term);
  b.make(sig::ZADD, {Term::var(SymID("eq_garbage")), Term::small_int(1)}); // Different offsets in `b`.
  Term rb = b.copy_from(ta, term);
  EXPECT_TRUE(a.equal(ra, b, rb));
  EXPECT_NE(ra, rb); // `==` is identity: same structure, but different blocks.
  Term other = b.copy_from(ta, binary(var("ak_x"), sig::ZLEQ, z(3)));
  EXPECT_FALSE(a.equal(ra, b, other));
}

/** The printing of formulas (it was the one of `TFormula`). */
TEST(FormulaArena, Print) {
  T term = all_kinds_formula();
  ::testing::internal::CaptureStdout();
  ta.print(term, true);
  std::string actual = ::testing::internal::GetCapturedStdout();
  EXPECT_EQ(actual,
    "% (var ak_x:Z ∧ \n"
    "% var ak_s:S(Z) ∧ \n"
    "% (ak_x ≤ 268435455) ∧ \n"
    "% (ak_x ≥ -268435457) ∧ \n"
    "% (ak_x ∈ {[1..3], 7}) ∧ \n"
    "% (int2real(ak_x) ≤. [1.25..1.5]) ∧ \n"
    "% (ak_b ⇔ (true ∨ ¬(ak_c))) ∧ \n"
    "% (ak_x + -5 + (ak_x * ak_y)) ∧ \n"
    "% search(input_order, indomain_min, ak_x) ∧ \n"
    "% minimize(ak_x) ∧ \n"
    "% (ak_s ⊆ {}))");
}

/** The reals are printed exactly, otherwise the interval printed might not contain the real number. */
TEST(FormulaArena, PrintReals) {
  auto printed = [](double lb, double ub) {
    Arena a;
    Term term = a.make_real(lb, ub);
    ::testing::internal::CaptureStdout();
    a.print(term, false);
    return ::testing::internal::GetCapturedStdout();
  };
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(printed(-2.5, -2.5), "-2.5");
  EXPECT_EQ(printed(0.1, 1), "[0.1000000000000000055511151231257827021181583404541015625..1]");
  EXPECT_EQ(std::stod(printed(1e-60, 1e-60)), 1e-60);
  EXPECT_EQ(printed(-inf, inf), "[-inf..inf]");
}

/** A block cannot start beyond `Term::MAX_OFFSET` words (4 GiB): this is an exception and not an assertion, otherwise the offset would silently wrap around in a release build. */
TEST(FormulaArena, OffsetLimit) {
  EXPECT_NO_THROW(Arena::check_offset(0));
  EXPECT_NO_THROW(Arena::check_offset(Term::MAX_OFFSET));
  EXPECT_THROW(Arena::check_offset(Term::MAX_OFFSET + 2), std::length_error);
}
