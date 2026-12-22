// The algebraic simplification of the ternary form, over a store of integers and over a store of floating-point numbers.

#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include "builders.hpp"
#include "lala/vstore.hpp"
#include "lala/zinterval.hpp"
#include "lala/finterval.hpp"
#include "lala/simplifier.hpp"

using namespace lala;
using namespace lala::testing;
using namespace battery;

namespace {
  /** The ternary constraints `cs` over the variables `vars` (with their initial domains), simplified by `algebraic_simplify`. */
  template <class Itv>
  struct Simplified {
    using Store = VStore<Itv, standard_allocator>;
    using Simp = Simplifier<Store, standard_allocator>;
    VarEnv<standard_allocator> env;
    abstract_ptr<Store> store;
    Arena a;
    std::unique_ptr<Simp> simp;
    SimplifierStats stats;

    Simplified(const std::vector<std::tuple<std::string, S::Tag, Itv>>& vars, std::initializer_list<T> cs) {
      AType aty = env.extends_abstract_dom();
      store = make_shared<Store, standard_allocator>(static_cast<int>(vars.size()));
      for(size_t i = 0; i < vars.size(); ++i) {
        AVar x = env.extends_vars(aty, SymID(std::get<0>(vars[i])), S(std::get<1>(vars[i])));
        EXPECT_EQ(x.vid(), static_cast<int>(i));
        EXPECT_TRUE((*store)[i].is_top());
        store->embed(i, std::get<2>(vars[i]));
      }
      for(T c : cs) { a.push_root(a.copy_from(ta, c)); }
      simp = std::make_unique<Simp>(aty, store);
      simp->init_env(env);
      simp->initialize_tnf(static_cast<int>(vars.size()), a, a.roots());
      stats.prepare_next_iteration();
      simp->algebraic_simplify(a, stats);
    }

    const Itv& dom(int i) const { return (*store)[i]; }

    /** The operator of the right side of the `i`-th constraint `x = (y <op> z)`. */
    SymID op_of(size_t i) const { return a.op(a.child(a.roots()[i], 1)); }
  };

  using ZItv = ZInterval<int>;
  using FItv = FInterval<double>;

  template <class Itv> Itv top() { return Itv::top(); }
  template <class Itv> Itv itv(int l, int u) { return Itv(l, u); }

  /** The name of the constant `k` in the store `Itv`, as created by `ternarize`. */
  template <class Itv> std::string constant_name(int k) {
    if constexpr(std::is_same_v<Itv, FItv>) { return real_constant_name(battery::make_tuple(double(k), double(k))); }
    else { return int_constant_name(k); }
  }

  template <class Itv>
  void equals_one_is_both_truth_values() {
    // x = (x = 1) holds for x = 0 and x = 1: it used to fix x to 1.
    std::string c1 = constant_name<Itv>(1);
    Simplified<Itv> s({{"x", S::Bool, top<Itv>()}, {c1, S::Int, itv<Itv>(1, 1)}},
      {binary(var("x"), sig::ZEQ, binary(var("x"), sig::ZEQ, var(c1.c_str())))});
    EXPECT_FALSE(s.store->is_bot());
    EXPECT_EQ(s.dom(0), itv<Itv>(0, 1));
  }

  template <class Itv>
  void leq_one_is_both_truth_values() {
    // x = (1 <= x) holds for x = 0 and x = 1: the constraint is eliminated, and `x` must stay a truth value.
    std::string c1 = constant_name<Itv>(1);
    Simplified<Itv> s({{"x", S::Bool, top<Itv>()}, {c1, S::Int, itv<Itv>(1, 1)}},
      {binary(var("x"), sig::ZEQ, binary(var(c1.c_str()), sig::ZLEQ, var("x")))});
    EXPECT_FALSE(s.store->is_bot());
    EXPECT_EQ(s.dom(0), itv<Itv>(0, 1));
  }

  template <class Itv>
  void other_truth_rules() {
    std::string c0 = constant_name<Itv>(0);
    std::string c5 = constant_name<Itv>(5);
    // x = (x = 0) has no solution.
    Simplified<Itv> s0({{"x", S::Bool, top<Itv>()}, {c0, S::Int, itv<Itv>(0, 0)}},
      {binary(var("x"), sig::ZEQ, binary(var("x"), sig::ZEQ, var(c0.c_str())))});
    EXPECT_TRUE(s0.store->is_bot());
    // x = (x = 5) holds only for x = 0.
    Simplified<Itv> s5({{"x", S::Bool, top<Itv>()}, {c5, S::Int, itv<Itv>(5, 5)}},
      {binary(var("x"), sig::ZEQ, binary(var("x"), sig::ZEQ, var(c5.c_str())))});
    EXPECT_EQ(s5.dom(0), itv<Itv>(0, 0));
  }

  /** `x = y + y` is rewritten into `x = y * 2` only if the constant `2` is a variable of the store, named for this store. */
  template <class Itv>
  void double_needs_the_constant() {
    T c = binary(var("x"), sig::ZEQ, binary(var("y"), sig::ZADD, var("y")));
    Simplified<Itv> without({{"x", S::Int, top<Itv>()}, {"y", S::Int, top<Itv>()}}, {c});
    EXPECT_EQ(without.op_of(0), sig::ZADD);
    std::string c2 = constant_name<Itv>(2);
    Simplified<Itv> with({{"x", S::Int, top<Itv>()}, {"y", S::Int, top<Itv>()}, {c2, S::Int, itv<Itv>(2, 2)}}, {c});
    ASSERT_EQ(with.op_of(0), sig::ZMUL);
    Term two = with.a.child(with.a.roots()[0], 1, 1);
    EXPECT_EQ(two.var(), SymID(c2));
  }
}

TEST(Simplifier, EqualsOneIsBothTruthValues) {
  equals_one_is_both_truth_values<ZItv>();
  equals_one_is_both_truth_values<FItv>();
}

TEST(Simplifier, LeqOneIsBothTruthValues) {
  leq_one_is_both_truth_values<ZItv>();
  leq_one_is_both_truth_values<FItv>();
}

TEST(Simplifier, OtherTruthRules) {
  other_truth_rules<ZItv>();
  other_truth_rules<FItv>();
}

TEST(Simplifier, DoubleNeedsTheConstant) {
  double_needs_the_constant<ZItv>();
  double_needs_the_constant<FItv>();
}

/** `4 = y * y` gives `y in [-2..2]` over integers. Over floating-point numbers, the store does not know that `y` is an integer: the domain is unchanged. */
TEST(Simplifier, PerfectSquareOnlyOverIntegers) {
  Simplified<ZItv> sz({{"k", S::Int, ZItv(4, 4)}, {"y", S::Int, ZItv::top()}}, {binary(var("k"), sig::ZEQ, binary(var("y"), sig::ZMUL, var("y")))});
  EXPECT_EQ(sz.dom(1), ZItv(-2, 2));
  Simplified<FItv> sf({{"k", S::Int, FItv(4, 4)}, {"y", S::Int, FItv::top()}}, {binary(var("k"), sig::ZEQ, binary(var("y"), sig::ZMUL, var("y")))});
  EXPECT_TRUE(sf.dom(1).is_top());
}

/** The real constraints have no simplification rule: they are kept, without printing a message (it used to print "Unsupported operator" for each). */
TEST(Simplifier, RealConstraintsAreKept) {
  ::testing::internal::CaptureStdout();
  Simplified<FItv> s({{"x", S::Real, FItv(0, 1)}, {"y", S::Real, FItv(2, 3)}, {"z", S::Real, FItv::top()}, {"b", S::Real, FItv::top()}},
    {binary(var("z"), sig::ZEQ, binary(var("x"), sig::RADD, var("y"))),
     binary(var("b"), sig::ZEQ, binary(var("x"), sig::RLEQ, var("y")))});
  EXPECT_EQ(::testing::internal::GetCapturedStdout(), "");
  EXPECT_EQ(s.op_of(0), sig::RADD);
  EXPECT_EQ(s.op_of(1), sig::RLEQ);
  EXPECT_TRUE(s.dom(2).is_top());
  EXPECT_TRUE(s.dom(3).is_top());
}

namespace {
  /** The roots of `s` after `deinterpret`: the domain constraint following `var x` for each remaining variable `x`. */
  template <class Itv>
  std::map<std::string, Term> deinterpreted_domains(Simplified<Itv>& s) {
    s.simp->eliminate_useless_variables(s.a, s.a.roots(), s.stats);
    s.simp->deinterpret(s.a, false);
    std::map<std::string, Term> domains;
    auto roots = s.a.roots();
    for(size_t i = 0; i + 1 < roots.size(); ++i) {
      if(s.a.is_exists(roots[i])) {
        domains[s.a.exists_var(roots[i]).str()] = roots[i + 1];
      }
    }
    return domains;
  }

  /** `t` is `x <op> [k..k]`. */
  ::testing::AssertionResult is_real_bound(const Arena& a, Term t, SymID op, const char* x, double k) {
    if(!a.is_app_of(t, op)) { return ::testing::AssertionFailure() << "not an application of " << op.str(); }
    if(a.child(t, 0).var() != SymID(x)) { return ::testing::AssertionFailure() << "not a bound of " << x; }
    if(!a.is_real(a.child(t, 1))) { return ::testing::AssertionFailure() << "the bound is not a real number"; }
    logic_real r = a.real(a.child(t, 1));
    if(battery::get<0>(r) != k || battery::get<1>(r) != k) {
      return ::testing::AssertionFailure() << "the bound is [" << battery::get<0>(r) << ".." << battery::get<1>(r) << "], not " << k;
    }
    return ::testing::AssertionSuccess();
  }
}

/** Over floating-point numbers, the domains of the real variables are written with their exact bounds (they used to be truncated to integers, e.g. `x ∈ [0.25, 0.75]` was written `x ∈ {0}`). */
TEST(Simplifier, DeinterpretKeepsRealBounds) {
  double inf = FItv::top().ub().load();
  Simplified<FItv> s({{"x", S::Real, FItv(0.25, 0.75)}, {"y", S::Real, FItv(-2.5, inf)}, {"v", S::Real, FItv(-inf, 1.5)},
                      {"h", S::Real, FItv(0.5, 0.5)}, {"w", S::Real, FItv::top()}},
    {binary(var("w"), sig::ZEQ, binary(var("x"), sig::RADD, var("y"))),
     binary(var("w"), sig::ZEQ, binary(var("v"), sig::RADD, var("h")))});
  auto domains = deinterpreted_domains(s);
  ASSERT_EQ(domains.size(), 5u);
  Term x = domains["x"];
  ASSERT_TRUE(s.a.is_app_of(x, sig::AND));
  EXPECT_TRUE(is_real_bound(s.a, s.a.child(x, 0), sig::RGEQ, "x", 0.25));
  EXPECT_TRUE(is_real_bound(s.a, s.a.child(x, 1), sig::RLEQ, "x", 0.75));
  EXPECT_TRUE(is_real_bound(s.a, domains["y"], sig::RGEQ, "y", -2.5));
  EXPECT_TRUE(is_real_bound(s.a, domains["v"], sig::RLEQ, "v", 1.5));
  EXPECT_TRUE(is_real_bound(s.a, domains["h"], sig::REQ, "h", 0.5));
  EXPECT_TRUE(s.a.is_true(domains["w"]));
}

/** Over integers, the domains are written with integer bounds, as before. */
TEST(Simplifier, DeinterpretIntegerBounds) {
  Simplified<ZItv> s({{"x", S::Int, ZItv(1, 4)}, {"y", S::Int, ZItv(-2, ZItv::top().ub().load())}, {"w", S::Int, ZItv::top()}},
    {binary(var("w"), sig::ZEQ, binary(var("x"), sig::ZADD, var("y")))});
  auto domains = deinterpreted_domains(s);
  ASSERT_EQ(domains.size(), 3u);
  Term x = domains["x"];
  ASSERT_TRUE(s.a.is_app_of(x, sig::IN));
  Term set = s.a.child(x, 1);
  ASSERT_TRUE(s.a.is_set(set));
  EXPECT_EQ(s.a.int_value(s.a.child(set, 0)), 1);
  EXPECT_EQ(s.a.int_value(s.a.child(set, 1)), 4);
  Term y = domains["y"];
  ASSERT_TRUE(s.a.is_app_of(y, sig::ZGEQ));
  EXPECT_EQ(s.a.int_value(s.a.child(y, 1)), -2);
}

/** An eliminated real variable is substituted by its exact value, an eliminated integer variable by its integer value. */
TEST(Simplifier, SubstituteEliminatedVariables) {
  Simplified<FItv> s({{"x", S::Real, FItv(0.25, 0.75)}, {"w", S::Real, FItv::top()}, {"z", S::Real, FItv(0.1, 0.1)}, {"k", S::Int, FItv(3, 3)}},
    {binary(var("w"), sig::ZEQ, binary(var("x"), sig::RADD, var("x")))});
  s.simp->eliminate_useless_variables(s.a, s.a.roots(), s.stats);
  Term z = s.simp->substitute(s.a, Term::var(SymID("z")));
  ASSERT_TRUE(s.a.is_real(z));
  EXPECT_EQ(battery::get<0>(s.a.real(z)), 0.1);
  EXPECT_EQ(battery::get<1>(s.a.real(z)), 0.1);
  Term k = s.simp->substitute(s.a, Term::var(SymID("k")));
  ASSERT_TRUE(s.a.is_int(k));
  EXPECT_EQ(s.a.int_value(k), 3);
}
