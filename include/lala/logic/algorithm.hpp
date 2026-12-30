// Copyright 2022 Pierre Talbot

#ifndef LALA_CORE_ALGORITHM_HPP
#define LALA_CORE_ALGORITHM_HPP

#include "ast.hpp"
#include <map>
#include <optional>
#include <unordered_map>

namespace lala {

/* The read-only functions take the arena of the formula and the formula, a `Term` of this arena. */

/** \return `true` if `term` has the shape `variable <sig> constant`. */
template <class Alloc>
CUDA NI bool is_v_op_constant(const FormulaArena<Alloc>& arena, Term term, SymID sig) {
  return arena.is_app(term)
    && arena.op(term) == sig
    && arena.child(term, 0).is_var()
    && arena.is_constant(arena.child(term, 1));
}

/** \return `true` if `term` has the shape `variable op integer constant`, e.g., `x < 4`. */
template <class Alloc>
CUDA NI bool is_v_op_z(const FormulaArena<Alloc>& arena, Term term, SymID sig) {
  return arena.is_app(term)
    && arena.op(term) == sig
    && arena.child(term, 0).is_var()
    && arena.is_int(arena.child(term, 1));
}

/** \return `true` if `term` has the shape `variable = variable` (integer, real or polymorphic equality) or `variable <=> variable`. */
template <class Alloc>
CUDA NI bool is_var_equality(const FormulaArena<Alloc>& arena, Term term) {
  return arena.is_app(term)
    && (arena.op(term) == sig::ZEQ || arena.op(term) == sig::REQ || arena.op(term) == sig::EQ || arena.op(term) == sig::EQUIV)
    && arena.child(term, 0).is_var()
    && arena.child(term, 1).is_var();
}

/** Instantiates the polymorphic comparison `op` (`sig::EQ`, `sig::NEQ`, `sig::LEQ`, `sig::GEQ`, `sig::LT` or `sig::GT`) at the sort of `term`, as given by `arena.sort(term)`:
 * - Real numbers: the `R*` comparison (e.g., `sig::RLEQ`).
 * - Sets: `op` itself, since the polymorphic comparisons are the lexicographic order on sets, which has no monomorphic symbol. The inclusion order is `sig::SUBSETEQ`, `sig::SUPSETEQ`, etc.
 * - Otherwise: the `Z*` comparison (e.g., `sig::ZLEQ`). This covers integers, Booleans, and the formulas whose sort cannot be recovered without an environment (e.g., variables).
 */
template <class Alloc>
CUDA SymID instantiate_op(const FormulaArena<Alloc>& arena, SymID op, Term term) {
  assert(is_polymorphic_comparison(op));
  auto sort = arena.sort(term);
  if(sort.has_value() && sort->is_set()) {
    return op;
  }
  bool real = sort.has_value() && sort->is_real();
  switch(op) {
    case sig::EQ: return real ? sig::REQ : sig::ZEQ;
    case sig::NEQ: return real ? sig::RNEQ : sig::ZNEQ;
    case sig::LEQ: return real ? sig::RLEQ : sig::ZLEQ;
    case sig::GEQ: return real ? sig::RGEQ : sig::ZGEQ;
    case sig::LT: return real ? sig::RLT : sig::ZLT;
    default: return real ? sig::RGT : sig::ZGT;
  }
}

/** The equality predicate suited to a sort: `sig::EQUIV` for Booleans, `sig::ZEQ` for integers, `sig::REQ` for real numbers and the polymorphic `sig::EQ` otherwise (sets). */
template <class Allocator>
CUDA NI SymID eq_of_sort(const Sort<Allocator>& sort) {
  if(sort.is_bool()) { return sig::EQUIV; }
  else if(sort.is_int()) { return sig::ZEQ; }
  else if(sort.is_real()) { return sig::REQ; }
  else { return sig::EQ; }
}

/** The equality predicate suited to the result of the function symbol `sig` (the polymorphic `sig::EQ` when the result sort depends on the arguments). */
template <class Allocator = battery::standard_allocator>
CUDA NI SymID eq_of_result(SymID sig) {
  auto sort = result_sort_of<Allocator>(sig);
  return sort.has_value() ? eq_of_sort(*sort) : sig::EQ;
}

/** The equality predicate suited to the constant `c`. */
template <class Alloc>
CUDA NI SymID eq_of_value(const FormulaArena<Alloc>& arena, Term c) {
  auto sort = arena.sort(c);
  return sort.has_value() ? eq_of_sort(*sort) : sig::EQ;
}

/** The equality predicate suited to the variable declared in `decl` (an existential, possibly in a conjunction). */
template <class Alloc>
CUDA NI SymID eq_of_decl(const FormulaArena<Alloc>& arena, Term decl) {
  if(arena.is_exists(decl)) {
    return eq_of_sort(arena.exists_sort(decl));
  }
  else if(arena.is_app_of(decl, sig::AND) && arena.arity(decl) > 0) {
    return eq_of_decl(arena, arena.child(decl, 0));
  }
  return sig::EQ;
}

namespace impl {
  /** The first variable or quantifier of `term`, in depth-first order. */
  template <class Alloc>
  CUDA NI std::optional<Term> first_var(const FormulaArena<Alloc>& arena, Term term) {
    switch(term.kind()) {
      case TermKind::EXISTS:
      case TermKind::VAR:
        return term;
      case TermKind::APP: {
        for(Term c : arena.children(term)) {
          auto v = first_var(arena, c);
          if(v.has_value()) {
            return v;
          }
        }
        return {};
      }
      default: return {};
    }
  }

  template <class Alloc>
  CUDA NI int num_vars_in_app(const FormulaArena<Alloc>& arena, Term term) {
    int total = 0;
    for(Term c : arena.children(term)) {
      total += num_vars(arena, c);
    }
    return total;
  }

  template <class Alloc>
  CUDA NI int num_qf_vars(const FormulaArena<Alloc>& arena, Term term);

  template <class Alloc>
  CUDA NI int num_qf_vars_in_app(const FormulaArena<Alloc>& arena, Term term) {
    int total = 0;
    for(Term c : arena.children(term)) {
      total += num_qf_vars(arena, c);
    }
    return total;
  }

  template <class Alloc>
  CUDA NI int num_qf_vars(const FormulaArena<Alloc>& arena, Term term) {
    switch(term.kind()) {
      case TermKind::EXISTS: return 1;
      case TermKind::APP: return num_qf_vars_in_app(arena, term);
      default: return 0;
    }
  }

  template <class Alloc>
  CUDA NI bool has_n_vars_in_app(const FormulaArena<Alloc>& arena, Term term, int nvars, int& count);

  /** \return `true` if `num_vars(arena, term) == nvars`, `false` otherwise. */
  template <class Alloc>
  CUDA NI bool has_n_vars(const FormulaArena<Alloc>& arena, Term term, int nvars, int& count) {
    switch(term.kind()) {
      case TermKind::EXISTS:
      case TermKind::VAR:
        return ++count == nvars;
      case TermKind::APP: return has_n_vars_in_app(arena, term, nvars, count);
      default: return count == nvars;
    }
  }

  template <class Alloc>
  CUDA NI bool has_n_vars_in_app(const FormulaArena<Alloc>& arena, Term term, int nvars, int& count) {
    for(Term c : arena.children(term)) {
      has_n_vars(arena, c, nvars, count);
      if(count > nvars) {
        return false;
      }
    }
    return count == nvars;
  }
}

/** \return The first variable or quantifier occurring in the formula (in depth-first order), or the formula itself if it does not contain a variable. */
template <class Alloc>
CUDA Term var_in(const FormulaArena<Alloc>& arena, Term term) {
  auto v = impl::first_var(arena, term);
  return v.has_value() ? *v : term;
}

/** \return The number of variables occurring in `term`, including existential quantifiers and logical variables.
 * Each occurrence of a variable is added up (duplicates are counted). */
template <class Alloc>
CUDA NI int num_vars(const FormulaArena<Alloc>& arena, Term term)
{
  switch(term.kind()) {
    case TermKind::EXISTS:
    case TermKind::VAR:
      return 1;
    case TermKind::APP: return impl::num_vars_in_app(arena, term);
    default: return 0;
  }
}

/** \return The number of existential quantifiers. */
template <class Alloc>
CUDA size_t num_quantified_vars(const FormulaArena<Alloc>& arena, Term term) {
  return impl::num_qf_vars(arena, term);
}

/** \return `true` if `num_vars(arena, term) == 1`, `false` otherwise. */
template <class Alloc>
CUDA NI bool has_one_var(const FormulaArena<Alloc>& arena, Term term)
{
  int count = 0;
  return impl::has_n_vars(arena, term, 1, count);
}

template <class Alloc>
CUDA size_t num_constraints(const FormulaArena<Alloc>& arena, Term term)
{
  switch(term.kind()) {
    case TermKind::EXISTS: return 0;
    case TermKind::APP: {
      if(arena.op(term) == sig::AND) {
        int total = 0;
        for(Term c : arena.children(term)) {
          total += num_constraints(arena, c);
        }
        return total;
      }
    }
    default: return 1;
  }
}

/** We ignore all constraints not in ternary form. */
template <class Alloc>
CUDA size_t num_tcn_constraints(const FormulaArena<Alloc>& arena, Term term)
{
  if(is_tnf(arena, term)) {
    return 1;
  }
  switch(term.kind()) {
    case TermKind::APP: {
      if(arena.op(term) == sig::AND) {
        int total = 0;
        for(Term c : arena.children(term)) {
          total += num_tcn_constraints(arena, c);
        }
        return total;
      }
    }
    default: return 0;
  }
}

/** Negation of a total order comparison over integers, real numbers or of a polymorphic comparison, e.g., `sig::ZLEQ` is negated into `sig::ZGT`. */
CUDA inline SymID negate_arithmetic_comparison(SymID sig) {
  switch(sig) {
    case sig::ZEQ: return sig::ZNEQ;
    case sig::ZNEQ: return sig::ZEQ;
    case sig::ZLEQ: return sig::ZGT;
    case sig::ZGEQ: return sig::ZLT;
    case sig::ZLT: return sig::ZGEQ;
    case sig::ZGT: return sig::ZLEQ;
    case sig::REQ: return sig::RNEQ;
    case sig::RNEQ: return sig::REQ;
    case sig::RLEQ: return sig::RGT;
    case sig::RGEQ: return sig::RLT;
    case sig::RLT: return sig::RGEQ;
    case sig::RGT: return sig::RLEQ;
    case sig::EQ: return sig::NEQ;
    case sig::NEQ: return sig::EQ;
    case sig::LEQ: return sig::GT;
    case sig::GEQ: return sig::LT;
    case sig::LT: return sig::GEQ;
    case sig::GT: return sig::LEQ;
    default: assert(0); return sig;
  }
}

/** An application of a logical connector (`sig::AND`, `sig::OR`, `sig::IMPLY`, `sig::EQUIV`, `sig::NOT`, `sig::XOR`). */
template <class Alloc>
CUDA NI bool is_logical(const FormulaArena<Alloc>& arena, Term term) {
  return arena.is_app(term) && is_logical(arena.op(term));
}

/** An application of a predicate (comparisons, set membership and inclusions). */
template <class Alloc>
CUDA NI bool is_predicate(const FormulaArena<Alloc>& arena, Term term) {
  return arena.is_app(term) && is_predicate(arena.op(term));
}

/** True for the integer and real comparisons <=, <, >, >=, =, != */
template <class Alloc>
CUDA NI bool is_arithmetic_comparison(const FormulaArena<Alloc>& arena, Term term) {
  return arena.is_app(term) && is_arithmetic_comparison(arena.op(term));
}

/** True for the polymorphic operators =, != and the operators subset, subseteq, supset, supseteq */
template <class Alloc>
CUDA NI bool is_set_comparison(const FormulaArena<Alloc>& arena, Term term) {
 if(arena.is_app(term)) {
    switch(arena.op(term)) {
      case sig::EQ:
      case sig::NEQ:
      case sig::SUBSET:
      case sig::SUBSETEQ:
      case sig::SUPSET:
      case sig::SUPSETEQ:
        return true;
      default: break;
    }
  }
  return false;
}

/** True for the (integer, real and polymorphic) operators <=, <, >, >=, =, != and for subset, subseteq, supset, supseteq */
template <class Alloc>
CUDA NI bool is_comparison(const FormulaArena<Alloc>& arena, Term term) {
  if(arena.is_app(term)) {
    if(is_arithmetic_comparison(arena.op(term)) || is_polymorphic_comparison(arena.op(term))) {
      return true;
    }
    switch(arena.op(term)) {
      case sig::SUBSET:
      case sig::SUBSETEQ:
      case sig::SUPSET:
      case sig::SUPSETEQ:
        return true;
      default: break;
    }
  }
  return false;
}

/** Returns the converse of a comparison operator (see `is_comparison`). */
CUDA NI inline SymID converse_comparison(SymID sig) {
  switch(sig) {
    case sig::ZLEQ: return sig::ZGEQ;
    case sig::ZGEQ: return sig::ZLEQ;
    case sig::ZGT: return sig::ZLT;
    case sig::ZLT: return sig::ZGT;
    case sig::ZEQ: return sig;
    case sig::ZNEQ: return sig;
    case sig::RLEQ: return sig::RGEQ;
    case sig::RGEQ: return sig::RLEQ;
    case sig::RGT: return sig::RLT;
    case sig::RLT: return sig::RGT;
    case sig::REQ: return sig;
    case sig::RNEQ: return sig;
    case sig::LEQ: return sig::GEQ;
    case sig::GEQ: return sig::LEQ;
    case sig::GT: return sig::LT;
    case sig::LT: return sig::GT;
    case sig::EQ: return sig;
    case sig::NEQ: return sig;
    case sig::SUBSET: return sig::SUPSET;
    case sig::SUBSETEQ: return sig::SUPSETEQ;
    case sig::SUPSET: return sig::SUBSET;
    case sig::SUPSETEQ: return sig::SUBSETEQ;
    default:
      assert(false); // converse not supported for all operators.
      break;
  }
  return sig;
}

template <class Alloc>
std::optional<SymID> find_maximize_var(const FormulaArena<Alloc>& arena, Term term) {
  if(arena.is_app(term)) {
    if(arena.op(term) == sig::MAXIMIZE && arena.child(term, 0).is_var()) {
      return {arena.child(term, 0).var()};
    }
    else if(arena.op(term) == sig::AND) {
      for(Term c : arena.children(term)) {
        auto res = find_maximize_var(arena, c);
        if(res.has_value()) {
          return res;
        }
      }
    }
  }
  return std::nullopt;
}

template <class Alloc>
std::optional<typename FormulaArena<Alloc>::Existential> find_existential_of(const FormulaArena<Alloc>& arena, Term term, const SymID& var) {
  if(arena.is_exists(term)) {
    if(arena.exists_var(term) == var) {
      return {arena.exists(term)};
    }
  }
  else if(arena.is_app_of(term, sig::AND)) {
    for(Term c : arena.children(term)) {
      auto res = find_existential_of(arena, c, var);
      if(res.has_value()) {
        return res;
      }
    }
  }
  return std::nullopt;
}

struct PairHash {
  template <class T1, class T2>
  std::size_t operator()(const std::pair<T1, T2>& p) const {
    auto h1 = std::hash<T1>{}(p.first);
    auto h2 = std::hash<T2>{}(p.second);
    return h1 ^ (h2 << 1);
  }
};

// Those statistics ignore top-level conjunctions and top-level unary constraints.
struct FormulaStatistics {
  // Count all the function and predicate symbols occuring in the formula.
  std::unordered_map<SymID, size_t> ops;
  // Count all the predicate symbols occuring in the formula in a non-conjective logical context (e.g., below a sig::NOT, sig::OR, sig::IMPLY, sig::EQUIV).
  std::unordered_map<SymID, size_t> reified_predicates;
  // The number of occurrences of each logical variable in the formula. It is useful to compute `histogram_vars_degree`.
  std::unordered_map<SymID, size_t> vars_occurrences;
  // histogram_vars_degree[var_degree] = number of variables with degree var_degree in the formula.
  // Repetition of variables in the same constraints are counted.
  std::unordered_map<size_t, size_t> histogram_vars_degree;
  // histogram_constraints_degree[(predicate_symbol, constraint_degree)] = number of constraints of symbol predicate_symbol with degree constraint_degree in the formula.
  std::unordered_map<std::pair<SymID, size_t>, size_t, PairHash> histogram_contraints_degree;

  size_t num_vars = 0;
  size_t num_cons = 0;
  size_t num_var_occurrences = 0;

  FormulaStatistics() = default;
};

template <class Alloc>
size_t analyze_formula(const FormulaArena<Alloc>& arena, Term term, FormulaStatistics& stats, bool reified_context) {
  switch(term.kind()) {
    case TermKind::EXISTS: {
      stats.num_vars++;
      return 0;
    }
    case TermKind::VAR: {
      stats.vars_occurrences[term.var()] += 1;
      return 1;
    }
    case TermKind::APP: {
      // Extended symbols (e.g., search annotations) are not constraints.
      if(!arena.is_builtin(term)) {
        return 0;
      }
      SymID op = arena.op(term);
      auto children = arena.children(term);
      if(!reified_context) {
        if(op == sig::AND) {
          size_t occ_vars = 0;
          for(Term c : children) {
            occ_vars += analyze_formula(arena, c, stats, reified_context);
          }
          return occ_vars;
        }
        // We ignore top-level unary constraints.
        else if(has_one_var(arena, term)) {
          return 0;
        }
      }
      if(!reified_context) {
        stats.num_cons++;
      }
      size_t occ_vars = 0;
      for(Term c : children) {
        occ_vars += analyze_formula(arena, c, stats, true);
      }
      stats.ops[op] += (op != sig::ITE && children.size() > 2) ? children.size() - 1 : 1;
      if(reified_context && is_predicate(op)) {
        stats.reified_predicates[op] += 1;
      }
      stats.histogram_contraints_degree[{op, occ_vars}] += 1;
      return occ_vars;
    }
    default: return 0;
  }
}

template <class Alloc>
FormulaStatistics analyze_formula(const FormulaArena<Alloc>& arena, Term term) {
  FormulaStatistics stats;
  stats.num_var_occurrences = analyze_formula(arena, term, stats, false);
  for(const auto& [var, occ] : stats.vars_occurrences) {
    stats.histogram_vars_degree[occ] += 1;
  }
  return stats;
}

/* --- Construction on a `FormulaArena` ---
 * The following functions build their result in a `FormulaArena`.
 * A term is rebuilt only when one of its children changed or a simplification applies: on a formula already simplified, they allocate no block.
 * The stages `eval(arena)` and `normalize(arena, extra)` rewrite the roots of the arena in place (see `FormulaArena`). */

namespace impl {
  /** `sig(cs)`, reusing `original` (if valid) when it is already this term. */
  template <class Alloc>
  Term make_or_reuse(FormulaArena<Alloc>& arena, SymID sig, battery::span<const Term> cs, std::optional<Term> original) {
    if(original.has_value() && arena.is_app_of(*original, sig)) {
      auto oc = arena.children(*original);
      bool same = oc.size() == cs.size();
      for(size_t i = 0; same && i < cs.size(); ++i) {
        same = oc[i] == cs[i];
      }
      bool merges = false;
      if(same && is_associative(sig)) {
        for(size_t i = 0; i < cs.size() && !merges; ++i) {
          merges = arena.is_app_of(cs[i], sig);
        }
      }
      if(same && !merges) {
        return *original;
      }
    }
    return arena.make(sig, cs);
  }

  template <class Alloc>
  Term make_or_reuse(FormulaArena<Alloc>& arena, SymID sig, const battery::vector<Term, Alloc>& cs, std::optional<Term> original) {
    return make_or_reuse(arena, sig, battery::span<const Term>(cs.data(), cs.size()), original);
  }

  template <class Alloc>
  battery::vector<Term, Alloc> copy_children(const FormulaArena<Alloc>& arena, Term term) {
    auto cs = arena.children(term);
    battery::vector<Term, Alloc> res(arena.get_allocator());
    res.reserve(cs.size());
    for(size_t i = 0; i < cs.size(); ++i) {
      res.push_back(cs[i]);
    }
    return res;
  }

  template <class Alloc>
  bool is_bz(const FormulaArena<Alloc>& arena, Term term) {
    return term.is_bool() || arena.is_int(term);
  }

  template <class Alloc>
  bool is_app_n(const FormulaArena<Alloc>& arena, Term term, SymID sig, size_t n) {
    return arena.is_app_of(term, sig) && arena.arity(term) == n;
  }

  template <class Alloc>
  bool is_binary_bz(const FormulaArena<Alloc>& arena, battery::span<const Term> cs) {
    return cs.size() == 2 && is_bz(arena, cs[0]) && is_bz(arena, cs[1]);
  }

  template <class Alloc>
  bool is_binary_z(const FormulaArena<Alloc>& arena, battery::span<const Term> cs) {
    return cs.size() == 2 && arena.is_int(cs[0]) && arena.is_int(cs[1]);
  }
}

/** `v <sig> z` */
template <class Alloc>
Term make_v_op_z(FormulaArena<Alloc>& arena, SymID v, SymID sig, logic_int z) {
  return arena.make(sig, {Term::var(v), arena.make_int(z)});
}

template <class Alloc>
std::optional<Term> negate(FormulaArena<Alloc>& arena, Term term);

/** not(f1 \/ ... \/ fn) --> not(f1) /\ ... /\ not(fn), and dually. */
template <class Alloc>
std::optional<Term> de_morgan_law(FormulaArena<Alloc>& arena, SymID sig_neg, Term term) {
  size_t n = arena.arity(term);
  battery::vector<Term, Alloc> negs(arena.get_allocator());
  negs.reserve(n);
  for(size_t i = 0; i < n; ++i) {
    auto neg_i = negate(arena, arena.child(term, i));
    if(!neg_i.has_value()) {
      return {};
    }
    negs.push_back(*neg_i);
  }
  return arena.make(sig_neg, battery::span<const Term>(negs.data(), negs.size()));
}

template <class Alloc>
std::optional<Term> negate_eq(FormulaArena<Alloc>& arena, Term term) {
  assert(arena.arity(term) == 2);
  SymID sig = arena.op(term);
  Term l = arena.child(term, 0);
  Term r = arena.child(term, 1);
  if(l.is_bool()) {
    return arena.make(sig, {Term::boolean(!l.boolean()), r});
  }
  else if(r.is_bool()) {
    return arena.make(sig, {l, Term::boolean(!r.boolean())});
  }
  return arena.make(negate_arithmetic_comparison(sig), {l, r});
}

template <class Alloc>
std::optional<Term> negate(FormulaArena<Alloc>& arena, Term term) {
  if(arena.is_true(term)) {
    return Term::boolean(false);
  }
  else if(arena.is_false(term)) {
    return Term::boolean(true);
  }
  else if(term.is_var()) {
    return arena.make(sig::NOT, {term});
  }
  else if(arena.is_app(term) && is_builtin(arena.op(term))) {
    SymID sig = arena.op(term);
    switch(sig) {
      case sig::NOT: return arena.child(term, 0);
      case sig::ZEQ:
      case sig::REQ:
      case sig::EQ: return negate_eq(arena, term);
      case sig::ZNEQ: case sig::ZLEQ: case sig::ZGEQ: case sig::ZLT: case sig::ZGT:
      case sig::RNEQ: case sig::RLEQ: case sig::RGEQ: case sig::RLT: case sig::RGT:
      case sig::NEQ: case sig::LEQ: case sig::GEQ: case sig::LT: case sig::GT: {
        auto cs = impl::copy_children(arena, term);
        return arena.make(negate_arithmetic_comparison(sig), battery::span<const Term>(cs.data(), cs.size()));
      }
      case sig::SUBSET:
      case sig::SUBSETEQ:
      case sig::SUPSET:
      case sig::SUPSETEQ:
      case sig::IN:
        return arena.make(sig::NOT, {term});
      case sig::AND:
        return de_morgan_law(arena, sig::OR, term);
      case sig::OR:
        return de_morgan_law(arena, sig::AND, term);
      default:
        return {};
    }
  }
  return {};
}

namespace impl {
  /** `true` if `r` is a finite constant: the minimal and maximal values of `logic_int` represent the infinities. */
  inline bool is_finite_int(logic_int r) {
    return r != battery::limits<logic_int>::neg_inf() && r != battery::limits<logic_int>::inf();
  }

  /** Compute `r = a + b` (resp. `a - b`, `a * b` and `a ^ b`) and return `true` if the exact result is a finite constant.
   * Otherwise `r` is unchanged: the constants must not be folded, and it is up to the abstract domain to over-approximate the result. */
  inline bool add_fits(logic_int a, logic_int b, logic_int& r) {
    logic_int k;
    if(__builtin_add_overflow(a, b, &k) || !is_finite_int(k)) { return false; }
    r = k;
    return true;
  }

  inline bool sub_fits(logic_int a, logic_int b, logic_int& r) {
    logic_int k;
    if(__builtin_sub_overflow(a, b, &k) || !is_finite_int(k)) { return false; }
    r = k;
    return true;
  }

  inline bool mul_fits(logic_int a, logic_int b, logic_int& r) {
    logic_int k;
    if(__builtin_mul_overflow(a, b, &k) || !is_finite_int(k)) { return false; }
    r = k;
    return true;
  }

  inline bool pow_fits(logic_int a, logic_int b, logic_int& r) {
    if(b < 0) { return false; }
    if(a >= -1 && a <= 1) {
      r = (b == 0 || a == 1) ? 1 : (a == 0 ? 0 : (b % 2 == 0 ? 1 : -1));
      return true;
    }
    logic_int k = 1;
    for(logic_int i = 0; i < b; ++i) { // at most 63 iterations before an overflow since |a| >= 2.
      if(!mul_fits(k, a, k)) { return false; }
    }
    r = k;
    return true;
  }

  /** Evaluate the built-in symbol `sig` on its (evaluated) children `cs`: constant folding and the simplifications with neutral and absorbing elements.
   * `original` is the term `sig(cs)` if it already exists. */
  template <class Alloc>
  Term eval_app(FormulaArena<Alloc>& arena, SymID sig, const battery::vector<Term, Alloc>& csv, std::optional<Term> original) {
    battery::span<const Term> children(csv.data(), csv.size());
    auto mk_z = [&](logic_int v) { return arena.make_int(v); };
    auto t = [](bool b) { return Term::boolean(b); };
    auto reuse_residual = [&](SymID s, const battery::vector<Term, Alloc>& residual) {
      return make_or_reuse(arena, s, residual, original);
    };
    switch(sig) {
      case sig::AND:
      case sig::OR: {
        bool is_and = sig == sig::AND;
        battery::vector<Term, Alloc> residual(arena.get_allocator());
        for(size_t i = 0; i < children.size(); ++i) {
          if(is_and ? arena.is_false(children[i]) : arena.is_true(children[i])) {
            return t(!is_and);
          }
          else if(!(is_and ? arena.is_true(children[i]) : arena.is_false(children[i]))) {
            residual.push_back(children[i]);
          }
        }
        if(residual.size() == 0) { return t(is_and); }
        else if(residual.size() == 1) { return residual[0]; }
        else { return reuse_residual(sig, residual); }
      }
      case sig::IMPLY: {
        if(is_binary_bz(arena, children)) {
          return t(arena.is_false(children[0]) || arena.is_true(children[1]));
        }
        else if(children.size() == 2) {
          if(arena.is_true(children[0])) { return children[1]; }
          else if(arena.is_false(children[0])) { return t(true); }
          else if(arena.is_true(children[1])) { return t(true); }
          else if(arena.is_false(children[1])) {
            auto r = negate(arena, children[0]);
            if(r.has_value()) {
              return *r;
            }
          }
        }
        break;
      }
      case sig::EQUIV: {
        if(is_binary_bz(arena, children)) {
          return t(arena.is_true(children[0]) == arena.is_true(children[1]));
        }
        else if(children.size() == 2) {
          if(arena.is_true(children[0])) { return children[1]; }
          else if(arena.is_false(children[0])) { return arena.make(sig::NOT, {children[1]}); }
          else if(arena.is_true(children[1])) { return children[0]; }
          else if(arena.is_false(children[1])) { return arena.make(sig::NOT, {children[0]}); }
        }
        break;
      }
      case sig::NOT: {
        if(children.size() == 1 && is_bz(arena, children[0])) {
          return t(!arena.is_true(children[0]));
        }
        if(children.size() == 1 && is_app_n(arena, children[0], sig::NOT, 1)) {
          return arena.child(children[0], 0);
        }
        break;
      }
      case sig::XOR: {
        if(is_binary_bz(arena, children)) {
          return t(arena.is_true(children[0]) != arena.is_true(children[1]));
        }
        break;
      }
      case sig::ITE: {
        if(children.size() == 3 && is_bz(arena, children[0])) {
          return arena.is_true(children[0]) ? children[1] : children[2];
        }
        break;
      }
      case sig::ZEQ:
      case sig::REQ:
      case sig::EQ:
      case sig::ZNEQ:
      case sig::RNEQ:
      case sig::NEQ: {
        bool eq = sig == sig::ZEQ || sig == sig::REQ || sig == sig::EQ;
        if(children.size() == 2 && arena.is_constant(children[0]) && arena.is_constant(children[1])) {
          return t(arena.equal(children[0], children[1]) == eq);
        }
        if(sig == sig::ZEQ || sig == sig::ZNEQ) {
          // x + (-y) == 0  -->  x == y, and the same for `!=`.
          if(children.size() == 2 && is_app_n(arena, children[0], sig::ZADD, 2) && arena.is_int(children[1]) && arena.int_value(children[1]) == 0) {
            Term x = arena.child(children[0], 0);
            Term ny = arena.child(children[0], 1);
            if(x.is_var() && is_app_n(arena, ny, sig::ZNEG, 1) && arena.child(ny, 0).is_var()) {
              return arena.make(sig, {x, arena.child(ny, 0)});
            }
          }
        }
        if(sig == sig::ZNEQ) {
          // x + k != k2  -->  x != k2 - k
          logic_int k;
          if(children.size() == 2 && is_app_n(arena, children[0], sig::ZADD, 2) && is_bz(arena, children[1]) && is_bz(arena, arena.child(children[0], 1))
           && impl::sub_fits(arena.to_z(children[1]), arena.to_z(arena.child(children[0], 1)), k)) {
            return arena.make(sig::ZNEQ, {arena.child(children[0], 0), mk_z(k)});
          }
          // k != -x  -->  -k != x
          if(children.size() == 2 && is_bz(arena, children[0]) && is_app_n(arena, children[1], sig::ZNEG, 1) && arena.child(children[1], 0).is_var()) {
            return arena.make(sig::ZNEQ, {mk_z(-arena.to_z(children[0])), arena.child(children[1], 0)});
          }
          // -x != k  -->  x != -k
          if(children.size() == 2 && is_bz(arena, children[1]) && is_app_n(arena, children[0], sig::ZNEG, 1) && arena.child(children[0], 0).is_var()) {
            return arena.make(sig::ZNEQ, {arena.child(children[0], 0), mk_z(-arena.to_z(children[1]))});
          }
        }
        break;
      }
      case sig::ZLT: if(is_binary_z(arena, children)) { return t(arena.int_value(children[0]) < arena.int_value(children[1])); } break;
      case sig::ZLEQ: if(is_binary_z(arena, children)) { return t(arena.int_value(children[0]) <= arena.int_value(children[1])); } break;
      case sig::ZGT: if(is_binary_z(arena, children)) { return t(arena.int_value(children[0]) > arena.int_value(children[1])); } break;
      case sig::ZGEQ: if(is_binary_z(arena, children)) { return t(arena.int_value(children[0]) >= arena.int_value(children[1])); } break;
      case sig::ZMIN: if(is_binary_z(arena, children)) { return mk_z(battery::min(arena.int_value(children[0]), arena.int_value(children[1]))); } break;
      case sig::ZMAX: if(is_binary_z(arena, children)) { return mk_z(battery::max(arena.int_value(children[0]), arena.int_value(children[1]))); } break;
      case sig::ZNEG: {
        if(children.size() == 1 && is_bz(arena, children[0])) {
          logic_int k;
          if(impl::sub_fits(0, arena.to_z(children[0]), k)) { return mk_z(k); }
          break;
        }
        if(children.size() == 1 && is_app_n(arena, children[0], sig::ZNEG, 1)) {
          return arena.child(children[0], 0);
        }
        break;
      }
      case sig::ZABS: if(children.size() == 1 && is_bz(arena, children[0])) { return mk_z(abs(arena.to_z(children[0]))); } break;
      case sig::ZADD:
      case sig::ZMUL: {
        bool add = sig == sig::ZADD;
        battery::vector<Term, Alloc> residual(arena.get_allocator());
        logic_int acc = add ? 0 : 1;
        for(size_t i = 0; i < children.size(); ++i) {
          // The constants whose sum (or product) is not representable are not folded.
          if(!is_bz(arena, children[i])
           || !(add ? impl::add_fits(acc, arena.to_z(children[i]), acc) : impl::mul_fits(acc, arena.to_z(children[i]), acc))) {
            residual.push_back(children[i]);
          }
        }
        if(residual.size() == 0) {
          return mk_z(acc);
        }
        if(add) {
          if(acc != 0) { residual.push_back(mk_z(acc)); }
        }
        else {
          if(acc == 0) { return mk_z(0); }
          else if(acc == -1) { residual[0] = arena.make(sig::ZNEG, {residual[0]}); }
          else if(acc != 1) { residual.push_back(mk_z(acc)); }
        }
        if(residual.size() == 1) {
          return residual[0];
        }
        // The constants are folded at the end: the original term is reused if it already had this shape (e.g. `x + 3`).
        return make_or_reuse(arena, sig, residual, original);
      }
      case sig::ZSUB: {
        logic_int k;
        if(is_binary_bz(arena, children)) {
          if(impl::sub_fits(arena.to_z(children[0]), arena.to_z(children[1]), k)) { return mk_z(k); }
        }
        else if(children.size() == 2 && is_bz(arena, children[1]) && arena.to_z(children[1]) == 0) { return children[0]; }
        else if(children.size() == 2 && is_bz(arena, children[0]) && arena.to_z(children[0]) == 0) { return arena.make(sig::ZNEG, {children[1]}); }
        break;
      }
      case sig::ZTDIV:
      case sig::ZFDIV:
      case sig::ZCDIV:
      case sig::ZEDIV: {
        // A division by zero is undefined: it is not evaluated.
        if(is_binary_z(arena, children) && arena.int_value(children[1]) != 0) {
          logic_int a = arena.int_value(children[0]);
          logic_int b = arena.int_value(children[1]);
          switch(sig) {
            case sig::ZTDIV: return mk_z(battery::tdiv(a, b));
            case sig::ZFDIV: return mk_z(battery::fdiv(a, b));
            case sig::ZCDIV: return mk_z(battery::cdiv(a, b));
            default: return mk_z(battery::ediv(a, b));
          }
        }
        else if(children.size() == 2 && is_bz(arena, children[0]) && arena.to_z(children[0]) == 0) { return mk_z(0); }
        else if(children.size() == 2 && is_bz(arena, children[1]) && arena.to_z(children[1]) == 1) { return children[0]; }
        break;
      }
      case sig::ZTMOD: if(is_binary_z(arena, children) && arena.int_value(children[1]) != 0) { return mk_z(battery::tmod(arena.int_value(children[0]), arena.int_value(children[1]))); } break;
      case sig::ZFMOD: if(is_binary_z(arena, children) && arena.int_value(children[1]) != 0) { return mk_z(battery::fmod(arena.int_value(children[0]), arena.int_value(children[1]))); } break;
      case sig::ZCMOD: if(is_binary_z(arena, children) && arena.int_value(children[1]) != 0) { return mk_z(battery::cmod(arena.int_value(children[0]), arena.int_value(children[1]))); } break;
      case sig::ZEMOD: if(is_binary_z(arena, children) && arena.int_value(children[1]) != 0) { return mk_z(battery::emod(arena.int_value(children[0]), arena.int_value(children[1]))); } break;
      case sig::ZPOW: {
        logic_int k;
        if(is_binary_bz(arena, children)) {
          if(impl::pow_fits(arena.to_z(children[0]), arena.to_z(children[1]), k)) { return mk_z(k); }
        }
        else if(children.size() == 2 && is_bz(arena, children[1]) && arena.to_z(children[1]) == 0) { return mk_z(1); }
        break;
      }
      case sig::BOOL2INT: if(children.size() == 1 && is_bz(arena, children[0])) { return mk_z(arena.to_z(children[0]) != 0 ? 1 : 0); } break;
      case sig::INT2BOOL: if(children.size() == 1 && is_bz(arena, children[0])) { return t(arena.to_z(children[0]) != 0); } break;
      case sig::IN: {
        if(children.size() == 2 && is_bz(arena, children[0]) && arena.is_set(children[1])) {
          logic_int left = arena.to_z(children[0]);
          auto bounds = arena.children(children[1]);
          for(size_t i = 0; i < bounds.size(); i += 2) {
            if(is_bz(arena, bounds[i]) && is_bz(arena, bounds[i+1]) && left >= arena.to_z(bounds[i]) && left <= arena.to_z(bounds[i+1])) {
              return t(true);
            }
          }
          return t(false);
        }
        else if(children.size() == 2 && arena.is_set(children[1]) && arena.arity(children[1]) == 0) {
          return t(false);
        }
        break;
      }
      default: break;
    }
    return make_or_reuse(arena, sig, children, original);
  }
}

/** Syntactic simplification of `term`, bottom-up: each application of a built-in symbol is evaluated on its simplified children (see `impl::eval_app`). */
template <class Alloc>
Term eval(FormulaArena<Alloc>& arena, Term term) {
  if(!arena.is_app(term)) {
    return term;
  }
  size_t n = arena.arity(term);
  battery::vector<Term, Alloc> cs(arena.get_allocator());
  cs.reserve(n);
  bool changed = false;
  for(size_t i = 0; i < n; ++i) {
    Term c = arena.child(term, i);
    Term e = eval(arena, c);
    changed |= e != c;
    cs.push_back(e);
  }
  SymID op = arena.op(term);
  if(!is_builtin(op)) {
    return changed ? arena.make(op, battery::span<const Term>(cs.data(), cs.size()), false) : term;
  }
  return impl::eval_app(arena, op, cs, changed ? std::optional<Term>() : std::optional<Term>(term));
}

namespace impl {
  /** Replace the roots by `rs`, where a `true` root is dropped, a `false` root makes the formula false, and a conjunction is split. */
  template <class Alloc>
  void set_roots_simplified(FormulaArena<Alloc>& arena, const battery::vector<Term, Alloc>& rs) {
    arena.clear_roots();
    for(size_t i = 0; i < rs.size(); ++i) {
      if(arena.is_false(rs[i])) {
        arena.clear_roots();
        arena.push_root(Term::boolean(false));
        return;
      }
    }
    for(size_t i = 0; i < rs.size(); ++i) {
      if(!arena.is_true(rs[i])) {
        arena.push_root(rs[i], true);
      }
    }
  }
}

/** The stage `eval`: simplify each root of `arena` in place. */
template <class Alloc>
void eval(FormulaArena<Alloc>& arena) {
  battery::vector<Term, Alloc> rs(arena.get_allocator());
  auto roots = arena.roots();
  rs.reserve(roots.size());
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    rs.push_back(eval(arena, arena.roots()[i]));
  }
  impl::set_roots_simplified(arena, rs);
}

/** We do simple transformations on the formula to obtain a sort of normal form such that:
 * 1. For all c <op> t, where `c` is a constant and `t` a term, we transform it into t <converse-op> c, whenever <op> has a converse.
 * 2. For all t <op> v, where `v` is a variable and `t` a term (not a variable or constant), we transform it into v <converse-op> t, whenever <op> has a converse.
 * 3. Try to push sig::NOT inside the formula (see `negate`).
 * 4. Transform `not x` into `x = 0`.
 * 5. Transform `x in {v}` into `x = v`.
 *
 * This avoids to repeat the same transformation in different abstract domains.
 *
 * To avoid traversing several times the formula, `normalize` also collects the "extra logical" formulas (extended symbols, `sig::MINIMIZE`, `sig::MAXIMIZE`) met at the top of the conjunctions, in `extra`. */
template <class Alloc, class Alloc2>
Term normalize(FormulaArena<Alloc>& arena, Term term, battery::vector<Term, Alloc2>& extra, bool collect = true) {
  if(!arena.is_app(term)) {
    return term;
  }
  SymID op = arena.op(term);
  if(!is_builtin(op)) {
    if(collect) { extra.push_back(term); }
    return term;
  }
  SymID sig = op;
  if(collect && (sig == sig::MINIMIZE || sig == sig::MAXIMIZE)) {
    extra.push_back(term);
  }
  size_t n = arena.arity(term);
  if(sig == sig::NOT) {
    assert(n == 1);
    Term c = arena.child(term, 0);
    if(c.is_var()) {
      return arena.make(sig::ZEQ, {c, arena.make_int(0)});
    }
    Term fi = normalize(arena, c, extra, false);
    auto not_f = negate(arena, fi);
    if(not_f.has_value() && !arena.equal(*not_f, term)) {
      return normalize(arena, *not_f, extra, false);
    }
    return fi == c ? term : arena.make(sig::NOT, {fi});
  }
  if(n == 2 && is_comparison(arena, term) && arena.is_constant(arena.child(term, 0))) {
    Term k = arena.child(term, 0);
    Term r = normalize(arena, arena.child(term, 1), extra, false);
    return arena.make(converse_comparison(sig), {r, k});
  }
  else if(n == 2 && is_comparison(arena, term) && !arena.child(term, 0).is_var() && arena.child(term, 1).is_var()) {
    Term v = arena.child(term, 1);
    Term l = normalize(arena, arena.child(term, 0), extra, false);
    return arena.make(converse_comparison(sig), {v, l});
  }
  else if(n == 2 && sig == sig::IN && arena.is_set(arena.child(term, 1)) && arena.arity(arena.child(term, 1)) == 1
    && arena.equal(arena.child(arena.child(term, 1), 0), arena.child(arena.child(term, 1), 1)))
  {
    Term x = arena.child(term, 0);
    Term v = arena.child(arena.child(term, 1), 0);
    return arena.make(instantiate_op(arena, sig::EQ, v), {x, v});
  }
  battery::vector<Term, Alloc> cs(arena.get_allocator());
  cs.reserve(n);
  bool changed = false;
  for(size_t i = 0; i < n; ++i) {
    Term c = arena.child(term, i);
    Term normalized = normalize(arena, c, extra, collect && sig == sig::AND);
    changed |= normalized != c;
    cs.push_back(normalized);
  }
  return impl::make_or_reuse(arena, sig, cs, changed ? std::optional<Term>() : std::optional<Term>(term));
}

/** The stage `normalize`: normalize each root of `arena` in place, and collect the extra-logical roots in `extra`. */
template <class Alloc, class Alloc2>
void normalize(FormulaArena<Alloc>& arena, battery::vector<Term, Alloc2>& extra) {
  battery::vector<Term, Alloc> rs(arena.get_allocator());
  rs.reserve(arena.roots().size());
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    rs.push_back(normalize(arena, arena.roots()[i], extra));
  }
  arena.clear_roots();
  for(size_t i = 0; i < rs.size(); ++i) {
    arena.push_root(rs[i], true);
  }
}

namespace impl {
  /** The interval `[l..u]` of a set as a constraint on `term`. */
  template <class Alloc>
  Term itv_to_formula(FormulaArena<Alloc>& arena, Term term, Term l, Term u) {
    if(arena.equal(l, u)) {
      return arena.make(instantiate_op(arena, sig::EQ, l), {term, l});
    }
    SymID geq_sig = arena.is_set(l) ? sig::SUPSETEQ : instantiate_op(arena, sig::GEQ, l);
    SymID leq_sig = arena.is_set(l) ? sig::SUBSETEQ : instantiate_op(arena, sig::LEQ, l);
    Term geq = arena.make(geq_sig, {term, l});
    Term leq = arena.make(leq_sig, {term, u});
    return arena.make(sig::AND, {geq, leq});
  }
}

/** `t in {[l1..u1], ..., [lN..uN]}` as a disjunction of interval constraints, e.g., `t >= l1 /\ t <= u1` (`t = l1` if `l1 = u1`; the inclusion order for an interval of sets). */
template <class Alloc>
Term decompose_in_constraint(FormulaArena<Alloc>& arena, Term term) {
  if(impl::is_app_n(arena, term, sig::IN, 2) && arena.is_set(arena.child(term, 1))) {
    Term t = arena.child(term, 0);
    Term set = arena.child(term, 1);
    size_t k = arena.arity(set);
    if(k == 1) {
      return impl::itv_to_formula(arena, t, arena.child(set, 0), arena.child(set, 1));
    }
    battery::vector<Term, Alloc> disjunction(arena.get_allocator());
    disjunction.reserve(k);
    for(size_t i = 0; i < k; ++i) {
      disjunction.push_back(impl::itv_to_formula(arena, t, arena.child(set, 2*i), arena.child(set, 2*i + 1)));
    }
    return arena.make(sig::OR, battery::span<const Term>(disjunction.data(), disjunction.size()));
  }
  return term;
}

/** `t != u` as `t < u \/ t > u` (for integer, real and polymorphic disequalities). */
template <class Alloc>
Term decompose_arith_neq_constraint(FormulaArena<Alloc>& arena, Term term) {
  if(arena.is_app(term) && is_builtin(arena.op(term)) && arena.arity(term) == 2) {
    SymID sig = arena.op(term);
    if(sig == sig::ZNEQ || sig == sig::RNEQ || sig == sig::NEQ) {
      SymID lt = sig == sig::ZNEQ ? sig::ZLT : (sig == sig::RNEQ ? sig::RLT : sig::LT);
      SymID gt = sig == sig::ZNEQ ? sig::ZGT : (sig == sig::RNEQ ? sig::RGT : sig::GT);
      Term a = arena.child(term, 0);
      Term b = arena.child(term, 1);
      Term l = arena.make(lt, {a, b});
      Term g = arena.make(gt, {a, b});
      return arena.make(sig::OR, {l, g});
    }
  }
  return term;
}

/* --- Building a formula from the terms of a read-only arena ---
 * The new formula is built in a `scratch` arena owned by the caller, into which the terms of `src` are copied. */

/** `lhs <sig> rhs`, where `lhs` and `rhs` are terms of `src`. \return A term of `scratch`. */
template <class A, class A2>
Term make_binary_like(const FormulaArena<A>& src, Term lhs, SymID sig, Term rhs, FormulaArena<A2>& scratch) {
  Term l = scratch.copy_from(src, lhs);
  Term r = scratch.copy_from(src, rhs);
  return scratch.make(sig, {l, r});
}

/** The negation of `term`, a term of `src`. \return A term of `scratch`, or nothing if `term` cannot be negated. */
template <class A, class A2>
std::optional<Term> negate_like(const FormulaArena<A>& src, Term term, FormulaArena<A2>& scratch) {
  return negate(scratch, scratch.copy_from(src, term));
}

/* --- Queries on the formula held by an arena (the conjunction of its roots) --- */

template <class Alloc>
size_t num_quantified_vars(const FormulaArena<Alloc>& arena) {
  size_t n = 0;
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    n += num_quantified_vars(arena, arena.roots()[i]);
  }
  return n;
}

template <class Alloc>
size_t num_constraints(const FormulaArena<Alloc>& arena) {
  size_t n = 0;
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    n += num_constraints(arena, arena.roots()[i]);
  }
  return n;
}

template <class Alloc>
std::optional<SymID> find_maximize_var(const FormulaArena<Alloc>& arena) {
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    auto x = find_maximize_var(arena, arena.roots()[i]);
    if(x.has_value()) {
      return x;
    }
  }
  return std::nullopt;
}

template <class Alloc>
std::optional<typename FormulaArena<Alloc>::Existential> find_existential_of(const FormulaArena<Alloc>& arena, const SymID& var) {
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    auto e = find_existential_of(arena, arena.roots()[i], var);
    if(e.has_value()) {
      return e;
    }
  }
  return std::nullopt;
}

template <class Alloc>
FormulaStatistics analyze_formula(const FormulaArena<Alloc>& arena) {
  FormulaStatistics stats;
  for(size_t i = 0; i < arena.roots().size(); ++i) {
    stats.num_var_occurrences += analyze_formula(arena, arena.roots()[i], stats, false);
  }
  for(const auto& [var, occ] : stats.vars_occurrences) {
    stats.histogram_vars_degree[occ] += 1;
  }
  return stats;
}

}

#endif
