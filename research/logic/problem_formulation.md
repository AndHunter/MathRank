# Formal task

For a fixed domain (D = \mathbb Z^n) (QF_LIA) or (D = \mathbb R^n) (QF_LRA), and an explicit, shared variable signature, define (S(A)=\{x\in D:A(x)\}\). `FORWARD` means (A\Rightarrow B\), equivalently (S(A)\subseteq S(B)\), and (B\not\Rightarrow A\). `REVERSE` is the converse. `EQUIVALENT` is mutual implication, `INCOMPARABLE` is neither direction, and `UNKNOWN` means at least one solver direction is unresolved. Contradictions and tautologies are flagged before the main benchmark; all main pilot formulas are ordinary.

The verifier checks unsatisfiability of (A\land\neg B\). SAT yields a counterexample that is replayed against both formulas; UNKNOWN (including timeout) is never treated as non-implication. QF_LIA and QF_LRA are separate universes. No implicit renaming of variables or coercion of integer to real domains is allowed. A future alignment (\pi\) must be explicit and checked before comparing (A(x)\) with (B(\pi(x))\).

Strict bounds differ from weak bounds on reals; for integers, (x>c\) is equivalent to (x\ge c+1\) when (c\) is integer. The generator includes both cases. Implication is transitive, but this property is **not** used to add cross-split pairs. Arbitrary implication says nothing about equivalence of Olympiad word problems or transfer of a proof/solution method.

The bounded input grammar supports Boolean `and`, `or`, `not`, comparisons `< <= > >= == !=`, and integer-coefficient affine arithmetic. It rejects calls, attributes, comprehensions, powers, variable products, divisions, quantifiers and oversized ASTs. It is a safe parser for this research fragment, not a general SMT-LIB or LaTeX parser.
