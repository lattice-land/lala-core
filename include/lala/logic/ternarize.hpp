#ifndef LALA_CORE_TERNARIZE_HPP
#define LALA_CORE_TERNARIZE_HPP

#include "ast.hpp"
#include "env.hpp"
#include "algorithm.hpp"
#include "formula_arena.hpp"

namespace lala {

/** The constants of the ternary form are named variables `__CONSTANT_<k>` (`__CONSTANT_m<k>` for `-k`).
 * The temporary variables are anonymous (see `SymID::fresh`). */
template <class F>
bool is_constant_var(const F& x) {
  if(x.is(F::LV) && x.lv().is_named()) {
    return x.lv().str().starts_with("__CONSTANT_");
  }
  return false;
}

template <class F>
int value_of_constant(const F& x) {
  assert(is_constant_var(x));
  std::string varname = x.lv().str().substr(11);
  varname[0] = varname[0] == 'm' ? '-' : varname[0];
  return std::stoi(varname);
}

template <class F>
CUDA bool is_tnf(const F& f) {
  return f.is_binary() && f.seq(0).is_variable() &&
    (f.op() == sig::ZEQ || f.op() == sig::EQUIV) &&
    f.seq(1).is_binary() && f.seq(1).seq(0).is_variable() &&
    f.seq(1).seq(1).is_variable();
}

namespace impl {
  inline bool is_neq(SymID sig) {
    return sig == sig::ZNEQ || sig == sig::RNEQ || sig == sig::NEQ;
  }

  inline bool is_ternary_op(SymID sig) {
    return sig == sig::ZMAX || sig == sig::ZMIN || sig == sig::ZEQ || sig == sig::ZLEQ
      || (is_builtin(sig) && !is_logical(sig) && !is_predicate(sig) && !is_z_modulus(sig) && !is_conversion(sig));
  }
}

/** A constraint is in extended ternary form if it is either unary (without sig::NEQ, sig::IN) or of the form `x = (y <op> z)`. */
template <class F>
bool is_extended_ternary_form(const F& f) {
  using impl::is_neq;
  using impl::is_ternary_op;
  int vars = num_vars(f);
  return (vars == 1 && (f.is(F::E) || (f.is_binary() && !is_neq(f.op()) && f.op() != sig::IN && (f.seq(0).is_variable() || f.seq(1).is_variable()) && (f.seq(0).is_constant() || f.seq(1).is_constant())))) ||
    (vars == 3 && f.is_binary() && f.op() == sig::ZEQ &&
       ((f.seq(0).is_variable() && f.seq(1).is_binary() && is_ternary_op(f.seq(1).op()) && f.seq(1).seq(0).is_variable() && f.seq(1).seq(1).is_variable())
     || (f.seq(1).is_variable() && f.seq(0).is_binary() && is_ternary_op(f.seq(0).op()) && f.seq(0).seq(0).is_variable() && f.seq(0).seq(1).is_variable())));
}

namespace impl {

/** The ternarization of the formula held by a `FormulaArena` (see `ternarize`).
 * The new terms are added to the arena, and `create` replaces the roots: the existentials, then the constraints.
 * The existentials and the constraints already in extended ternary form keep their reference. */
template <class Alloc, class Env>
class Ternarizer
{
public:
  using arena_type = FormulaArena<Alloc>;
  using T = Term<Alloc>;

private:
  arena_type& arena;
  const Env& env;
  battery::vector<Ref, Alloc> conjunction;
  battery::vector<Ref, Alloc> existentials;
  /** `exists_pos[s]` is the position in `existentials` of the variable whose symbol has the identifier `s`, or -1.
   * Symbols are dense (see `SymbolTable`), so this costs 4 bytes per symbol instead of a hash map entry. */
  std::vector<int> exists_pos;

  void set_exists_pos(SymID x, int pos) {
    assert(x.is_valid());
    if(exists_pos.size() <= static_cast<size_t>(x.id())) {
      exists_pos.resize(std::max(static_cast<size_t>(x.id()) + 1, SymbolTable::instance().size()), -1);
    }
    exists_pos[x.id()] = pos;
  }

  std::optional<int> exists_pos_of(SymID x) const {
    if(x.is_valid() && static_cast<size_t>(x.id()) < exists_pos.size() && exists_pos[x.id()] != -1) {
      return exists_pos[x.id()];
    }
    return {};
  }

  Ref mk(SymID sig, std::initializer_list<Ref> cs) { return arena.make(sig, cs); }
  Ref k(logic_int v) { return arena.make_int(v); }
  bool is_var(Ref r) const { return r.is_var(); }
  bool is_binary(Ref r) const { return arena.is_app(r) && is_builtin(arena.op(r)) && arena.arity(r) == 2; }
  bool is_unary(Ref r) const { return arena.is_app(r) && is_builtin(arena.op(r)) && arena.arity(r) == 1; }
  SymID sig(Ref r) const { return arena.op(r); }
  Ref child(Ref r, size_t i) const { return arena.child(r, i); }
  bool is_constant(Ref r) const { return impl::is_constant(arena, r); }
  bool is_constant_var(Ref r) const { return ::lala::is_constant_var(T(arena, r)); }
  int value_of_constant(Ref r) const { return ::lala::value_of_constant(T(arena, r)); }

  Ref introduce_var(SymID var_name, const Sort<Alloc>& sort) {
    assert(!env.contains(var_name));
    assert(!exists_pos_of(var_name).has_value());
    existentials.push_back(arena.make_exists(var_name, sort));
    set_exists_pos(var_name, existentials.size() - 1);
    return Ref::var(var_name);
  }

  /** Temporary variables are anonymous: they take no space in the `SymbolTable`. */
  Ref introduce_int_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Int)); }
  Ref introduce_bool_var() { return introduce_var(SymID::fresh(), Sort<Alloc>(Sort<Alloc>::Bool)); }

public:
  /** The environment is helpful to recover the sort of the free variables. */
  Ternarizer(arena_type& arena, const Env& env): arena(arena), env(env), conjunction(arena.get_allocator()), existentials(arena.get_allocator()) {}

  /** The variable `__CONSTANT_<k>`, which is equal to the constant `f` (an integer or a Boolean).
   * If this variable already exists, it is returned. */
  Ref ternarize_constant(Ref f) {
    logic_int index = impl::to_z(arena, f);
    std::string name = "__CONSTANT_" + (index < 0 ? std::string("m") : std::string("")) + std::to_string(abs(index));
    SymID var_name(name);
    if(exists_pos_of(var_name).has_value() || env.contains(var_name)) {
      return Ref::var(var_name);
    }
    auto sort = T(arena, f).sort();
    Ref var = introduce_var(var_name, *sort);
    conjunction.push_back(mk(sig::ZEQ, {var, f}));
    return var;
  }

private:
  /** Push a unary constraint if the ternary constraint `x = y <s> z` can be simplified,
   * i.e., `1 <=> y <= z`, `0 <=> y <= z` or `1 <=> y == z` where `y` or `z` is a constant. */
  bool simplify_to_unary(Ref x, Ref y, SymID s, Ref z) {
    if(is_constant_var(x) && (is_constant_var(y) || is_constant_var(z)) &&
      (s == sig::ZLEQ || (s == sig::ZEQ && value_of_constant(x) == 1)))
    {
      Ref yv = is_constant_var(y) ? k(value_of_constant(y)) : y;
      Ref zv = is_constant_var(z) ? k(value_of_constant(z)) : z;
      if(value_of_constant(x) == 0) {
        conjunction.push_back(mk(sig::ZGT, {yv, zv}));
      }
      else {
        conjunction.push_back(mk(s, {yv, zv}));
      }
      return true;
    }
    return false;
  }

  /** Push the ternary constraint `x = y <s> z`, and return `x`. */
  Ref push_ternary(Ref x, Ref y, SymID s, Ref z) {
    if(simplify_to_unary(x, y, s, z)) {
      return x;
    }
    // x = y - z ~~> y = x + z
    if(s == sig::ZSUB) {
      conjunction.push_back(mk(sig::ZEQ, {y, mk(sig::ZADD, {x, z})}));
      return x;
    }
    conjunction.push_back(mk(sig::ZEQ, {x, mk(s, {y, z})}));
    return x;
  }

  Ref ternarize_unary(Ref f, bool toplevel = false) {
    Ref x = ternarize(child(f, 0));
    SymID s = sig(f);
    switch(s) {
      // -x ~~> t = 0 - x
      case sig::ZNEG: {
        Ref t = push_ternary(introduce_int_var(), ternarize(k(0)), sig::ZSUB, x);
        if(toplevel) {
          return ternarize(mk(sig::ZNEQ, {t, k(0)}), true);
        }
        return t;
      }
      // |x| ~~> t1 = 0 - x /\ t2 = max(x, t1) /\ t2 >= 0
      case sig::ZABS: {
        Ref t1 = ternarize(mk(sig::ZNEG, {x}));
        Ref t2 = introduce_int_var();
        compute(mk(sig::ZEQ, {t2, mk(sig::ZMAX, {x, t1})}));
        compute(mk(sig::ZGEQ, {t2, k(0)}));
        if(toplevel) {
          return ternarize(mk(sig::ZNEQ, {t2, k(0)}), true);
        }
        return t2;
      }
      // not x ~~> ternarize(x = 0) ~~> t = (x = 0)
      case sig::NOT: {
        // At toplevel, `not x` holds when `x = 0` (for a Boolean in {0,1} as for an integer, which is true when different from 0).
        if(toplevel) {
          compute(mk(sig::ZEQ, {x, k(0)}));
          return x;
        }
        return ternarize(mk(sig::ZEQ, {x, k(0)}));
      }
      // In the ternary form, Booleans are integers in {0,1}, hence `bool2int(x)` is `x`.
      case sig::BOOL2INT: {
        // At toplevel, `bool2int(x)` holds when `x = 1`.
        if(toplevel) {
          compute(mk(sig::ZEQ, {x, k(1)}));
        }
        return x;
      }
      // int2bool(x) ~~> ternarize(x != 0)
      case sig::INT2BOOL: return ternarize(mk(sig::ZNEQ, {x, k(0)}), toplevel);
      case sig::MINIMIZE:
      case sig::MAXIMIZE: {
        conjunction.push_back(mk(s, {x}));
        return x;
      }
      default: {
        printf("%% Detected during ternarization (during preprocessing): Unary operator %s not supported\n", string_of_sig(s));
        printf("%% In formula: "); arena.print(f); printf("\n");
        exit(EXIT_FAILURE);
      }
    }
  }

  bool is_boolean(Ref f) {
    assert(f.is_var());
    auto pos = exists_pos_of(f.var());
    if(pos.has_value()) {
      return arena.exists_sort(existentials[*pos]).is_bool();
    }
    auto var_opt = env.variable_of(f.var());
    if(var_opt.has_value()) {
      return var_opt->get().sort.is_bool();
    }
    assert(false); // undeclared variable.
    return false;
  }

  /** Let `t` be a variable in a logical context, e.g. `X \/ Y`.
   * If `t` is an integer, the semantics is that `t` is true whenever `t != 0`, and not only when `t == 1`. */
  Ref booleanize(Ref t, SymID s) {
    if(is_logical(s) && !is_boolean(t)) {
      return ternarize(mk(sig::ZNEQ, {t, k(0)}));
    }
    return t;
  }

  Ref ternarize_binary(Ref f, bool toplevel) {
    if(sig(f) == sig::IN && is_var(child(f, 0)) && arena.is_set(child(f, 1))) {
      if(toplevel) {
        compute(decompose_in_constraint(arena, f));
        // The decomposition of `x in S` does not capture the approximation `x >= min(S) /\ x <= max(S)`.
        // Therefore, we still give this unary constraint to the interval store in order to over-approximate it,
        // unless the decomposition is also a unary constraint.
        if(arena.arity(child(f, 1)) > 1) {
          conjunction.push_back(f);
        }
        return Ref::boolean(true);
      }
      else {
        return ternarize(decompose_in_constraint(arena, f), toplevel);
      }
    }
    Ref t0;
    Ref t1;
    Ref t2;
    bool almost_ternary = false;
    // We first handle "almost ternarized" constraints.
    // If the symbol is already an equality with a variable on one side, we only need to ternarize the other half: `t0` is this variable.
    // This is only valid at toplevel: below, the equality is reified (`t = (x = y op z)`), as any other predicate.
    if(toplevel &&
       ((((is_var(child(f, 0)) || is_constant(child(f, 0))) && is_binary(child(f, 1)))
     ||((is_var(child(f, 1)) || is_constant(child(f, 1))) && is_binary(child(f, 0))))
     && (sig(f) == sig::EQUIV || sig(f) == sig::ZEQ)))
    {
      int left = is_binary(child(f, 0));
      int right = is_binary(child(f, 1));
      // A membership (`sig::IN`) on the right side is decomposed, and ternarized again.
      if(sig(child(f, right)) == sig::IN) {
        return ternarize(mk(sig(f), {child(f, left), decompose_in_constraint(arena, child(f, right))}), toplevel);
      }
      t0 = ternarize(child(f, left));
      f = child(f, right);
      toplevel = false;
      almost_ternary = true;
    }
    SymID s = sig(f);
    t1 = ternarize(child(f, 0));
    t1 = booleanize(t1, s);
    t2 = ternarize(child(f, 1));
    t2 = booleanize(t2, s);
    // We introduce a new temporary variable `t0`.
    // Its sort is decided by the result of the operator, and whether we are at toplevel or not.
    if(!almost_ternary) {
      // We don't need to create t0 for these formulas at toplevel.
      if(toplevel && (s == sig::ZNEQ || s == sig::XOR || s == sig::IMPLY || s == sig::ZGT || s == sig::ZLT)) {}
      else if(is_logical(s) || is_predicate(s)
        || ((s == sig::ZMIN || s == sig::ZMAX) && is_boolean(t1) && is_boolean(t2)))
      {
        t0 = toplevel ? ternarize_constant(k(1)) : introduce_bool_var();
      }
      else {
        t0 = toplevel ? ternarize_constant(k(1)) : introduce_int_var();
      }
    }
    switch(s) {
      case sig::AND:
      case sig::ZMIN: return push_ternary(t0, t1, sig::ZMIN, t2);
      case sig::OR:
      case sig::ZMAX: return push_ternary(t0, t1, sig::ZMAX, t2);
      case sig::ZEQ:
      case sig::EQUIV: return push_ternary(t0, t1, sig::ZEQ, t2);
      // x xor y ~~> t1 = not t2 /\ t1 = (x = y)
      case sig::ZNEQ:
      case sig::XOR: {
        if(toplevel) {
          return push_ternary(ternarize_constant(k(0)), t1, sig::ZEQ, t2);
        }
        push_ternary(ternarize(mk(sig::NOT, {t0})), t1, sig::ZEQ, t2);
        return t0;
      }
      case sig::IMPLY: return ternarize(mk(sig::OR, {mk(sig::NOT, {t1}), t2}), toplevel);
      case sig::ZLEQ: return push_ternary(t0, t1, sig::ZLEQ, t2);
      // x >= y ~~> y <= x
      case sig::ZGEQ: return push_ternary(t0, t2, sig::ZLEQ, t1);
      // x > y ~~> !(x <= y)
      case sig::ZGT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(k(0)), t1, sig::ZLEQ, t2);
        }
        push_ternary(ternarize(mk(sig::NOT, {t0})), t1, sig::ZLEQ, t2);
        return t0;
      }
      // x < y ~~> y > x ~~> !(y <= x)
      case sig::ZLT: {
        if(toplevel) {
          return push_ternary(ternarize_constant(k(0)), t2, sig::ZLEQ, t1);
        }
        push_ternary(ternarize(mk(sig::NOT, {t0})), t2, sig::ZLEQ, t1);
        return t0;
      }
      case sig::ZTMOD:
      case sig::ZEMOD:
      case sig::ZFMOD:
      case sig::ZCMOD: {
        // x mod y ~~> x - y * (x div y), i.e. x mod y = t ~~> x = t + y * (x div y); the value of the modulo is `t`, not `x`.
        SymID div_sig = corresponding_z_division(s);
        push_ternary(t1, t0, sig::ZADD, ternarize(mk(sig::ZMUL, {t2, mk(div_sig, {t1, t2})}), false));
        return t0;
      }
      default: {
        return push_ternary(t0, t1, s, t2);
      }
    }
  }

  std::pair<Ref, Ref> binarize_middle(Ref f) {
    size_t n = arena.arity(f);
    assert(n > 2);
    SymID s = sig(f);
    battery::vector<Ref, Alloc> left(arena.get_allocator());
    battery::vector<Ref, Alloc> right(arena.get_allocator());
    size_t i;
    for(i = 0; i < n / 2; ++i) {
      left.push_back(child(f, i));
    }
    for(; i < n; ++i) {
      right.push_back(child(f, i));
    }
    Ref l = left.size() == 1 ? left.back() : arena.make(s, battery::span<const Ref>(left.data(), left.size()));
    Ref r = right.size() == 1 ? right.back() : arena.make(s, battery::span<const Ref>(right.data(), right.size()));
    Ref tl = ternarize(l);
    Ref tr = ternarize(r);
    return {tl, tr};
  }

  Ref ternarize_nary(Ref f, bool toplevel) {
    SymID s = sig(f);
    size_t n = arena.arity(f);
    if(is_associative(s)) {
      auto [t1, t2] = binarize_middle(f);
      return ternarize(mk(s, {t1, t2}), toplevel);
    }
    Ref tmp = ternarize(mk(s, {child(f, 0), child(f, 1)}));
    for(size_t i = 2; i + 1 < n; i++) {
      tmp = ternarize(mk(s, {tmp, child(f, i)}));
    }
    return ternarize(mk(s, {tmp, child(f, n - 1)}), toplevel);
  }

  Ref ternarize(Ref f, bool toplevel = false) {
    if(f.is_var()) {
      if(toplevel) {
        // A Boolean variable is in {0,1}, hence it holds when `f = 1`.
        if(is_boolean(f)) {
          compute(mk(sig::ZEQ, {f, k(1)}));
          return f;
        }
        // An integer variable holds when it is different from 0.
        return ternarize(mk(sig::ZNEQ, {f, k(0)}), true);
      }
      return f;
    }
    else if(f.is_bool() || arena.is_int(f)) {
      if(toplevel) {
        // A false constraint makes the formula unsatisfiable: it must be kept (a true constraint can be dropped).
        if(impl::to_z(arena, f) == 0) {
          conjunction.push_back(Ref::boolean(false));
          return Ref::boolean(false);
        }
        return Ref::boolean(true);
      }
      return ternarize_constant(f);
    }
    else if(arena.is_set(f)) {
      return f;
    }
    else if(is_unary(f)) {
      return ternarize_unary(f, toplevel);
    }
    else if(is_binary(f)) {
      return ternarize_binary(f, toplevel);
    }
    else if(arena.is_app(f) && is_builtin(arena.op(f)) && arena.arity(f) > 2) {
      return ternarize_nary(f, toplevel);
    }
    printf("%% Detected during ternarization (during preprocessing): unsupported formula.");
    arena.print(f);
    printf("\n");
    exit(EXIT_FAILURE);
  }

public:
  void compute(Ref f) {
    if(arena.is_app_of(f, sig::AND)) {
      size_t n = arena.arity(f);
      for(size_t i = 0; i < n; ++i) {
        compute(child(f, i));
      }
    }
    else if(arena.is_exists(f)) {
      existentials.push_back(f);
      set_exists_pos(arena.exists_var(f), existentials.size() - 1);
    }
    // Either it is unary, an extended formula or already in ternary form, or it must be ternarized.
    else if(!(arena.is_app(f) && !is_builtin(arena.op(f))) && !is_extended_ternary_form(T(arena, f))) {
      ternarize(f, true);
    }
    else {
      conjunction.push_back(f);
    }
  }

  /** Replace the roots of the arena by the existentials and the constraints in ternary form. */
  void create() {
    arena.clear_roots();
    for(size_t i = 0; i < existentials.size(); ++i) {
      arena.push_root(existentials[i], false);
    }
    for(size_t i = 0; i < conjunction.size(); ++i) {
      arena.push_root(conjunction[i], false);
    }
  }
};

} // namespace impl

/**
 * The stage `ternarize`: the formula held by `arena` (the conjunction of its roots) is transformed into a conjunction of formulas of this form:
 * 1. `x <op> c` where `c` is a constant.
 * 2. `x = (y <op> z)` where `<op>` is a binary integer operator, either arithmetic or a comparison (`sig::ZEQ`, `sig::ZLEQ`).
 * This ternary form is used by the lala-pc/PIR solver.
 * In this form, Booleans are integers in {0,1}: `sig::BOOL2INT` is erased and `sig::INT2BOOL(x)` becomes `x != 0`.
 * The roots are replaced by the existentials and the constraints of the ternary form, whose new terms are written in the same arena.
 * The temporary variables are anonymous (`SymID::fresh`), and each constant `k` is a variable `__CONSTANT_<k>` (`constants` are introduced first).
 */
template <class Alloc, class Env = VarEnv<battery::standard_allocator>>
void ternarize(FormulaArena<Alloc>& arena, const Env& env = Env(), const std::vector<int>& constants = {}) {
  impl::Ternarizer<Alloc, Env> ternarizer(arena, env);
  for(int c : constants) {
    ternarizer.ternarize_constant(arena.make_int(c));
  }
  battery::vector<Ref, Alloc> input(arena.get_allocator());
  input.reserve(arena.roots().size());
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    input.push_back(arena.roots()[i]);
  }
  for(size_t i = 0; i < input.size(); ++i) {
    ternarizer.compute(input[i]);
  }
  ternarizer.create();
}

} // namespace lala

#endif // LALA_CORE_TERNARIZE_HPP
