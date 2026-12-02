#set page(margin: 2.2cm)
#set text(size: 11pt, lang: "en")
#set par(justify: true)
#set heading(numbering: "1.")

#let thm(title, body) = block(fill: luma(245), inset: 10pt, radius: 4pt, width: 100%)[*#title* \ #body]
#let pf(body) = [*Proof.* #body #h(1fr) $square.filled$]

= Overview

*Goal.* We observe points $x_i, y_j$ and a transport plan $hat(pi)$. We look for a symmetric PSD matrix $A$ with $"Tr"(A) = 1$ such that $hat(pi)$ is optimal for the cost $-x_i^top A y_j$. The _master problem_ on a set $E$ of edges $(i,j)$ maximises a margin $delta$. The algorithm loops: solve the master, add violated edges, drop edges with slack.

*The proof in four steps.*
+ The master is well posed (Lemmas 3–4): its feasible set is compact, so it has a unique _lexicographic_ maximiser $v^*(E)$. To get compactness we use a sufficient "connector" condition on the mandatory edges (Lemma 2); it is not shown to be necessary.
+ Adding a violated edge strictly lowers $v^*$ in lexicographic order (Lemma 5).
+ Dropping an edge with strict slack does not change $v^*$ (Theorem 1).
+ Hence $v^*$ strictly decreases at every iteration and there are finitely many edge sets, so the algorithm stops (Theorem 2). At the stop, the output solves the full problem (Proposition 1).

*A cheaper tie-break (Section 6, added).* Solving for the full lexicographic order can need up to $N$ sequential LP solves. Section 6 shows that *two* solves per iteration suffice: solve for the margin $delta$, then, on the resulting face, maximise a *single fixed linear functional* $chevron.l r, dot chevron.r$ chosen once before the run. For all $r$ outside one fixed Lebesgue-null set (depending only on the data, not on the run), this gives a well-defined unique point at every step, and Lemmas 5, Theorem 1, Theorem 2 and Proposition 1 all hold with this point in place of $v^*$. This is proved, not assumed.

*Difference with the previous version.* There is no tree assumption on $S$. The variables $f, g$ are kept in the problem instead of being eliminated by tree propagation. The mandatory set becomes $B = S union R$, where $R$ is a small "connector" set (one extra edge if $S$ is connected). The constraints $delta >= 0$ and $A in cal(A)$ are written into the feasible set, and compactness is proved from them.

= Setting

== Data and notation

Let $m, n >= 1$, $[m] := {1, dots, m}$ and $[n] := {1, dots, n}$. The data are:
- source points $x_1, dots, x_m in RR^d$ and target points $y_1, dots, y_n in RR^d$;
- the observed plan $hat(pi) in RR^(m times n)_(>= 0)$, with marginals $a_i := sum_j hat(pi)_(i j)$ and $b_j := sum_i hat(pi)_(i j)$. We assume all $a_i > 0$ and $b_j > 0$.

Let $Pi(a,b)$ be the set of all $pi in RR^(m times n)_(>= 0)$ with row sums $a$ and column sums $b$. In particular $hat(pi) in Pi(a,b)$. The *support of the observed plan* is
$ S := "supp"(hat(pi)) = { (i,j) in [m] times [n] : hat(pi)_(i j) > 0 }. $
We also assume $S != [m] times [n]$; otherwise there is no inequality constraint and no margin to maximise.

Let $bb(S)^d$ be the space of real symmetric $d times d$ matrices. For $A in bb(S)^d$ define the cost $c_(i j)(A) := -x_i^top A y_j$, which is linear in $A$, and the admissible set
$ cal(A) := { A in bb(S)^d : A succ.eq 0, "Tr"(A) = 1 }. $

*Support graph.* $G_S$ is the bipartite graph with $m$ source nodes, $n$ target nodes, and one edge for each pair in $S$. Since all $a_i, b_j > 0$, every node has at least one edge, and every edge joins a source to a target. So every connected component of $G_S$ contains at least one source node and at least one target node. *We make no assumption on $G_S$*: it may be a tree, a forest, or contain cycles.

== The master problem

A point of the master is $w = (delta, A, f, g) in W := RR times bb(S)^d times RR^m times RR^n$. For an edge $e = (i,j) in [m] times [n]$ define the two affine functions
$ sigma_e (w) := f_i + g_j - c_(i j)(A), quad h_e (w) := sigma_e (w) + delta. $
($sigma_e$ is the _dual score_; $h_e (w) > 0$ means that $e$ is violated with margin $delta$.) For every $E$ with $S subset.eq E subset.eq [m] times [n]$ let
$ P(E) := { w in W : A in cal(A), quad g_1 = 0, quad delta >= 0, quad sigma_e (w) = 0 quad forall e in S, quad h_e (w) <= 0 quad forall e in E backslash S }. $
The *master problem* is $max { delta : w in P(E) }$. The condition $g_1 = 0$ removes the shift $(f, g) |-> (f + s, g - s)$, which changes nothing else. Each $P(E)$ is convex (a linear system intersected with $cal(A)$), and $P(E') subset.eq P(E)$ whenever $E subset.eq E'$. We write $P_"full" := P([m] times [n])$.

*Coordinates and lexicographic order.* $W$ is identified with $RR^N$ by listing the coordinates in a fixed order: first $delta$, then the entries $A_(k l)$ with $k <= l$, then $f_1, dots, f_m$, then $g_1, dots, g_n$. For $v != w$, write $v attach(succ, br: "lex") w$ if $v - w$ has a strictly positive first non-zero coordinate, and $v attach(succ.eq, br: "lex") w$ if $v attach(succ, br: "lex") w$ or $v = w$. This is a total order.

== The only assumption on the data

*(A1) Realisability.* There exists $A^* in cal(A)$ such that $hat(pi)$ is an optimal plan in $Pi(a,b)$ for the cost $c_(i j)(A^*)$.

#thm("Lemma 1 (what the master certifies).")[
(a) If $w in P_"full"$, then $hat(pi)$ is optimal in $Pi(a,b)$ for the cost $c(A)$, where $A$ is the matrix component of $w$. \
(b) Under (A1), $P_"full" != emptyset$. Hence $P(E) != emptyset$ for every $E supset.eq S$, and every $P(E)$ contains a point with $delta = 0$.
]
#pf[
(a) Let $pi in Pi(a,b)$. For all $(i,j)$ we have $sigma_(i j)(w) <= -delta <= 0$, i.e. $c_(i j)(A) >= f_i + g_j$, with equality on $S$. Since $pi$ has marginals $a, b$,
$ chevron.l c(A), pi chevron.r >= sum_(i j) pi_(i j) (f_i + g_j) = a^top f + b^top g. $
On the other hand $hat(pi)$ is supported on $S$ where equality holds, so $chevron.l c(A), hat(pi) chevron.r = a^top f + b^top g$. Hence $chevron.l c(A), pi chevron.r >= chevron.l c(A), hat(pi) chevron.r$.

(b) The transport problem for $c(A^*)$ is a feasible, bounded linear programme. By strong duality and complementary slackness, there are $(f,g)$ with $f_i + g_j <= c_(i j)(A^*)$ for all $(i,j)$, with equality on $S$ (because $hat(pi)$ is optimal). Replace $(f,g)$ by $(f + g_1, g - g_1)$ so that $g_1 = 0$. Then $(0, A^*, f, g) in P_"full"$. Finally $P_"full" subset.eq P(E)$ for every $E$.
]

== Connector condition

For $S subset.eq E subset.eq [m] times [n]$ let $D(E)$ be the directed graph whose vertices are the connected components of $G_S$, with one arc $K -> L$ for each edge $(i,j) in E backslash S$, where $K$ is the component containing source node $i$ and $L$ the component containing target node $j$. Loops ($K = L$) are allowed.

*Condition (C) on $E$:* $D(E)$ is strongly connected and has at least one arc.

_Why it is natural (only a sufficient condition)._ Shifting $f$ by $+s$ on the source nodes of a component $K$ and $g$ by $-s$ on its target nodes keeps all equalities on $S$. It changes the inequality of an edge from $K$ to another component $L$ by $+s$, and of an edge from $L$ to $K$ by $-s$. If only one direction is present, $s$ can be pushed to $-infinity$ (or $+infinity$) and, when $E$ has no edge inside a single component, $delta$ is unbounded above, so the master may have no maximiser. Condition (C) rules this out. We do not claim that (C) is necessary.

#thm("Lemma 2 (connectors).")[
(a) If $E subset.eq E'$ and $E$ satisfies (C), then $E'$ satisfies (C). \
(b) There is a set $R subset.eq ([m] times [n]) backslash S$ with $|R| <= max(1, p)$, where $p$ is the number of components of $G_S$, such that $S union R$ satisfies (C). If $G_S$ is connected ($p = 1$), one edge suffices.
]
#pf[
(a) Adding edges adds arcs and keeps the vertices, so strong connectivity and "at least one arc" are preserved.

(b) Let $K_1, dots, K_p$ be the components. If $p >= 2$, pick in each $K_k$ a source node $i_k$ and a target node $j_k$, which exist by the remark in Section 2.1. Let $R := { (i_k, j_(k+1)) : k = 1, dots, p }$ with $j_(p+1) := j_1$. These pairs are not in $S$ because they join different components, and they give the directed cycle $K_1 -> K_2 -> dots -> K_p -> K_1$, which is strongly connected. If $p = 1$, take $R := {e}$ for any $e in ([m] times [n]) backslash S$, which exists since $S != [m] times [n]$. This is a loop on the single vertex.
]

*From now on* $R$ is fixed as in Lemma 2(b) and we set the *mandatory set* $B := S union R$. Every edge set $E$ considered below satisfies $B subset.eq E$, hence (C) by Lemma 2(a).

= The master is well posed

#thm("Lemma 3 (compactness).")[
Assume (A1) and let $B subset.eq E subset.eq [m] times [n]$. Then $P(E)$ is non-empty, convex and compact.
]
#pf[
Non-emptiness is Lemma 1(b) and convexity was noted above. The set $P(E)$ is closed, as an intersection of closed sets ($cal(A)$ is closed, the rest are linear equalities and inequalities). It remains to show that it is bounded.

For $A in cal(A)$ with eigenvalues $lambda_k >= 0$ and $sum_k lambda_k = 1$ we get $norm(A)_F^2 = sum_k lambda_k^2 <= (sum_k lambda_k)^2 = 1$. So $cal(A)$ is bounded.

Suppose $P(E)$ is unbounded: there are $w^k = (delta^k, A^k, f^k, g^k) in P(E)$ with $t_k := norm((delta^k, f^k, g^k)) -> infinity$. Passing to a subsequence, $(delta^k, f^k, g^k) / t_k -> (tilde(delta), tilde(f), tilde(g))$, a vector of norm $1$. Divide every constraint by $t_k$. Because $c_(i j)(A^k)$ stays bounded, in the limit
$ tilde(delta) >= 0, quad tilde(g)_1 = 0, quad tilde(f)_i + tilde(g)_j = 0 quad (i,j) in S, quad tilde(f)_i + tilde(g)_j + tilde(delta) <= 0 quad (i,j) in E backslash S. $

_Step 1: structure on the components of $G_S$._ If $(i,j) in S$ then $tilde(f)_i = -tilde(g)_j$. Two source nodes $i, i'$ in the same component are joined by an alternating path $i, j, i'', dots$ in $G_S$, and along it $tilde(f)$ takes the same value at consecutive source nodes: $tilde(f)_i = -tilde(g)_j = tilde(f)_(i'')$. Hence $tilde(f)$ is constant on the source nodes of each component $K$; call the value $tau_K$. Every target node $j$ of $K$ has an $S$-edge $(i,j)$ with $i in K$, so $tilde(g)_j = -tau_K$.

_Step 2: arcs._ For $(i,j) in E backslash S$ with $i in K$, $j in L$, the last inequality reads $tau_K - tau_L + tilde(delta) <= 0$. This is one inequality per arc $K -> L$ of $D(E)$.

_Step 3._ By (C), $D(E)$ has an arc $K -> L$ and (strong connectivity) a directed path from $L$ back to $K$, hence a closed directed walk with $ell >= 1$ arcs. Summing the inequalities of Step 2 along it, the $tau$ terms telescope and $ell tilde(delta) <= 0$. With $tilde(delta) >= 0$ this gives $tilde(delta) = 0$. Then $tau_K <= tau_L$ for every arc $K -> L$, and strong connectivity gives $tau_K <= tau_L$ and $tau_L <= tau_K$ for all pairs, so all $tau_K$ equal a common $tau$. Finally $tilde(g)_1 = 0$ gives $-tau = 0$.

So $(tilde(delta), tilde(f), tilde(g)) = 0$, contradicting norm $1$.
]

#thm("Lemma 4 (unique lexicographic maximiser).")[
Assume (A1) and $B subset.eq E$. There is a unique $v^*(E) in P(E)$ with $w attach(prec.eq, br: "lex") v^*(E)$ for all $w in P(E)$. Its $delta$-coordinate is $delta^*(E) := max { delta : w in P(E) } >= 0$; in particular $v^*(E)$ solves the master problem.
]
#pf[
Set $P_0 := P(E)$, which is non-empty and compact by Lemma 3. For $k = 1, dots, N$ let $P_k$ be the set of maximisers of the $k$-th coordinate over $P_(k-1)$. Each $P_k$ is non-empty and compact (argmax of a continuous function on a compact set). Every coordinate is constant on $P_N$, so $P_N = {v^*}$ is a single point. Now let $w in P(E)$ with $w != v^*$, and let $k$ be the first coordinate where $w$ and $v^*$ differ. We show $w_j = v^*_j$ for all $j < k$ implies $w in P_(k-1)$: indeed $w in P_0$, and if $w in P_(j-1)$ and $w_j = v^*_j$ (the maximum of coordinate $j$ over $P_(j-1)$), then $w in P_j$. So $w in P_(k-1)$, hence $w_k <= v^*_k$, and since they differ, $w_k < v^*_k$. Thus $w attach(prec, br: "lex") v^*$. Uniqueness is clear since $attach(prec.eq, br: "lex")$ is a total order. The first coordinate is $delta$, so $delta^*(E)$ is the maximum of $delta$. It is $>= 0$ because $delta >= 0$ on $P(E)$.
]

= Inserting and removing edges

#thm("Lemma 5 (strict decrease under insertion).")[
Assume (A1). Let $B subset.eq E subset.eq E'$, and suppose some $e in E' backslash E$ is violated by $v^*(E)$, i.e. $h_e (v^*(E)) > 0$. Then $v^*(E) attach(succ, br: "lex") v^*(E')$.
]
#pf[
$P(E') subset.eq P(E)$, so $v^*(E') in P(E)$ and hence $v^*(E) attach(succ.eq, br: "lex") v^*(E')$. Since $v^*(E)$ violates the constraint $h_e <= 0$ of $P(E')$, we have $v^*(E) in.not P(E')$, so $v^*(E) != v^*(E')$. The inequality is therefore strict.
]

#thm("Theorem 1 (removing an edge with strict slack).")[
Assume (A1). Let $B subset.eq E$ and $e in E backslash B$ with $h_e (v^*(E)) < 0$. Then $v^*(E backslash {e}) = v^*(E)$.
]
#pf[
Put $E^- := E backslash {e}$ (note $B subset.eq E^-$, so Lemma 4 applies), $v := v^*(E)$ and $w := v^*(E^-)$. Since $P(E) subset.eq P(E^-)$ we have $w attach(succ.eq, br: "lex") v$. Suppose $w != v$, so $w attach(succ, br: "lex") v$.

Then $w in.not P(E)$: otherwise $w attach(prec.eq, br: "lex") v$ by Lemma 4. The sets $P(E)$ and $P(E^-)$ differ only by the constraint $h_e <= 0$, so $h_e (w) > 0$. For $lambda in [0,1]$ let $z(lambda) := (1 - lambda) v + lambda w$. As $h_e$ is affine,
$ h_e (z(lambda)) = (1 - lambda) h_e (v) + lambda h_e (w), $
which is negative at $lambda = 0$ and positive at $lambda = 1$. So there is $lambda^* in (0,1)$ with $h_e (z(lambda^*)) = 0$. Now:
- $z(lambda^*) in P(E^-)$ by convexity, and it satisfies $h_e <= 0$, so $z(lambda^*) in P(E)$.
- Let $k_0$ be the first coordinate where $w$ and $v$ differ, so $w_(k_0) > v_(k_0)$. Coordinates before $k_0$ agree in $w$ and $v$, hence in $z(lambda^*)$. At $k_0$, $z(lambda^*)_(k_0) = v_(k_0) + lambda^* (w_(k_0) - v_(k_0)) > v_(k_0)$. Thus $z(lambda^*) attach(succ, br: "lex") v$.

This contradicts the maximality of $v = v^*(E)$ on $P(E)$. Hence $w = v$.
]

= The algorithm and its termination

*Algorithm* (exact version, i.e. tolerance $0$; parameter $gamma >= 1$). Start from any $F_0$ with $B subset.eq F_0 subset.eq [m] times [n]$. For $t = 0, 1, dots$:
+ *Solve.* $v_t := v^*(F_t)$.
+ *Detect.* $Q_t := { e in ([m] times [n]) backslash F_t : h_e (v_t) > 0 }$. If $Q_t = emptyset$, stop and output $v_t$.
+ *Insert.* $V_t subset.eq ([m] times [n]) backslash F_t$ is the set of row-wise and column-wise top-$gamma$ edges by score $sigma_e (v_t)$ among edges outside $F_t$.
+ *Prune.* $T_t := { e in F_t backslash S : h_e (v_t) = 0 }$ (the active constraints) and $F_(t+1) := B union T_t union V_t$.

The only property of $V_t$ used below is *(V):* $V_t inter F_t = emptyset$, and $V_t inter Q_t != emptyset$ whenever $Q_t != emptyset$. It holds for the top-$gamma$ rule, for any $gamma >= 1$: let $s^*$ be the largest score $sigma_e (v_t)$ over edges outside $F_t$, attained in some row. The top-$gamma$ edges of that row (outside $F_t$) include at least one edge with score exactly $s^*$ (ties are broken arbitrarily, but an edge of score $s^*$ is always among the top one). If $Q_t != emptyset$ then $s^* + delta_t > 0$, so that edge is violated and lies in $Q_t$. Extra, non-violated edges in $V_t$ are harmless. Every $F_t$ contains $B$, so all $v_t$ are well defined by Lemma 4.

#thm("Theorem 2 (finite termination).")[
Assume (A1) and $B subset.eq F_0$. Assume that each master is solved exactly, returning its lexicographic maximiser $v^*(F_t)$, and that the tests $h_e = 0$ and $h_e > 0$ are exact. Then the algorithm stops after at most $2^(m n - |B|)$ iterations.
]
#pf[
Fix an iteration $t$ that does not stop, and let $hat(E)_t := B union T_t$.

_Claim: $v^*(hat(E)_t) = v_t$._ The edges of $F_t backslash hat(E)_t$ are not in $B$ and not active at $v_t$, hence (they satisfy $h_e (v_t) <= 0$) they have $h_e (v_t) < 0$. Remove them one at a time. At each step the current set $E'$ satisfies $B subset.eq E'$ and $v^*(E') = v_t$ (start: $v^*(F_t) = v_t$). The next edge $e$ has $h_e (v_t) < 0$, so Theorem 1 gives $v^*(E' backslash {e}) = v_t$. After the last removal, the set is $hat(E)_t$.

By (V) some $e in V_t$ satisfies $h_e (v_t) > 0$, and $V_t$ is disjoint from $F_t supset.eq hat(E)_t$. Lemma 5 with $E = hat(E)_t$ and $E' = hat(E)_t union V_t = F_(t+1)$ gives
$ v_t = v^*(hat(E)_t) attach(succ, br: "lex") v^*(F_(t+1)) = v_(t+1). $
So $(v_t)_t$ is strictly decreasing. Each $v_t$ is determined by $F_t$, and there are at most $2^(m n - |B|)$ sets $F$ with $B subset.eq F$. A strictly decreasing sequence never repeats a value, hence never repeats an edge set, so the algorithm stops within that many iterations.
]

#thm("Proposition 1 (correctness at termination).")[
Assume (A1). If the algorithm stops at $v_T = (delta_T, A_T, f_T, g_T)$, then $v_T = v^*([m] times [n])$. In particular $delta_T = max { delta : w in P_"full" }$, and $hat(pi)$ is optimal for the cost $c(A_T)$.
]
#pf[
At the stop, $h_e (v_T) <= 0$ for every $e$ outside $F_T$, and for $e in F_T backslash S$ this holds by feasibility. So $v_T in P_"full"$. Since $P_"full" subset.eq P(F_T)$ and $v_T$ is the lexicographic maximum over the larger set $P(F_T)$, it is also the lexicographic maximum over $P_"full"$. Its $delta$-coordinate is the maximum of $delta$ (Lemma 4), and $delta_T >= 0$. The last claim is Lemma 1(a).
]

*Finite tolerance.* Suppose the stop test is $h_e (v_T) <= "tol"$ for all $e$ outside $F_T$. Then $delta^*_"full" <= delta_T <= delta^*_"full" + "tol"$. The lower bound holds since $P_"full" subset.eq P(F_T)$. For the upper bound: if $delta_T >= "tol"$, then $(delta_T - "tol", A_T, f_T, g_T) in P_"full"$; if $delta_T < "tol"$, use $delta^*_"full" >= 0$.

= A cheaper alternative to full lexicographic order

Solving Lemma 4's coordinate-by-coordinate lex order can need up to $N$ sequential LP solves per iteration. Here we show that *two* solves suffice, using one fixed linear functional chosen once before the run, instead of $N$ coordinate objectives chosen one at a time.

== The two-stage order

Fix $r in RR^N backslash {0}$ (coordinates of $r$ read against the same ordered list used to define $attach(succ, br: "lex")$). For $B subset.eq E subset.eq [m] times [n]$, recall $delta^*(E) := max{delta(w) : w in P(E)}$ (Lemma 4) and set
$ P_1(E) := { w in P(E) : delta(w) = delta^*(E) }. $
Since $delta$ is continuous and $P(E)$ is compact (Lemma 3), $P_1(E)$ is a non-empty, compact, convex subset of $P(E)$.

#thm("Lemma 6 (genericity of the tie-break direction).")[
Assume (A1). There is a Lebesgue-null set $cal(N) subset RR^N$, depending only on the data ($x, y, hat(pi)$, hence on $S$ and $B$) and not on any run of the algorithm, such that for every $r in.not cal(N)$ and every $E$ with $B subset.eq E subset.eq [m] times [n]$, the function $chevron.l r, dot chevron.r$ attains its maximum over $P_1(E)$ at a unique point.
]
#pf[
Fix $E$. The function $h_E (r) := max_(w in P_1(E)) chevron.l r, w chevron.r$ is the support function of the non-empty compact convex set $P_1(E)$; it is finite for every $r in RR^N$ (the maximum is attained since $P_1(E)$ is compact) and convex, as a pointwise supremum of the linear functions $r |-> chevron.l r, w chevron.r$, $w in P_1(E)$. A convex function that is finite on all of $RR^N$ is locally Lipschitz, so by Rademacher's theorem it is differentiable outside a Lebesgue-null set $cal(N)(E) subset RR^N$.

At a point $r$ of differentiability, the subdifferential $partial h_E (r)$ is the singleton ${nabla h_E (r)}$. A standard fact about support functions identifies $partial h_E (r)$ with $"argmax"_(w in P_1(E)) chevron.l r, w chevron.r$: if $w_0$ attains the maximum, then for every $r'$, $h_E (r') >= chevron.l r', w_0 chevron.r = h_E (r) + chevron.l r' - r, w_0 chevron.r$, which is exactly the subgradient inequality for $w_0 in partial h_E (r)$; conversely every element of $partial h_E (r)$ satisfies this inequality for all $r'$, which forces it to attain the maximum at $r$ itself. Hence, for $r in.not cal(N)(E)$, the maximiser of $chevron.l r, dot chevron.r$ over $P_1(E)$ is unique.

There are at most $2^(m n - |B|)$ sets $E$ with $B subset.eq E subset.eq [m] times [n]$. Let $cal(N) := union_E cal(N)(E)$, a finite union of Lebesgue-null sets, hence Lebesgue-null.
]

From now on fix $r in.not cal(N)$. For $B subset.eq E$, let $w_r^*(E)$ denote the unique maximiser of $chevron.l r, dot chevron.r$ over $P_1(E)$, given by Lemma 6. Write $w attach(succ, br: "r") v$ to mean: $delta(w) > delta(v)$, or [$delta(w) = delta(v)$ and $chevron.l r, w chevron.r > chevron.l r, v chevron.r$]; and $attach(succ.eq, br: "r")$ for "$attach(succ, br: "r")$ or equal".

#thm([Lemma 7 (what $w_r^*(E)$ certifies).])[
For every $w in P(E)$ with $w != w_r^*(E)$, we have $w_r^*(E) attach(succ, br: "r") w$.
]
#pf[
Since $w_r^*(E) in P_1(E)$, $delta(w_r^*(E)) = delta^*(E) >= delta(w)$ for every $w in P(E)$ (definition of $delta^*(E)$). If $delta(w) < delta^*(E)$ we are done. Otherwise $delta(w) = delta^*(E)$, i.e. $w in P_1(E)$, and $chevron.l r, w_r^*(E) chevron.r >= chevron.l r, w chevron.r$ by definition of $w_r^*(E)$ as the maximiser over $P_1(E)$; since $w_r^*(E)$ is the *unique* such maximiser and $w != w_r^*(E)$, the inequality is strict.
]

== Insertion and removal, again

#thm("Lemma 8 (strict decrease under insertion, generic order).")[
Assume (A1). Let $B subset.eq E subset.eq E'$, and suppose some $e in E' backslash E$ is violated by $w_r^*(E)$. Then $w_r^*(E) attach(succ, br: "r") w_r^*(E')$.
]
#pf[
Identical to Lemma 5, with Lemma 7 in place of Lemma 4: $P(E') subset.eq P(E)$ gives $w_r^*(E') in P(E)$, so $w_r^*(E) attach(succ.eq, br: "r") w_r^*(E')$ by Lemma 7; violation of $e$ gives $w_r^*(E) in.not P(E')$, so $w_r^*(E) != w_r^*(E')$, making the inequality strict.
]

#thm("Theorem 3 (removing an edge with strict slack, generic order).")[
Assume (A1). Let $B subset.eq E$ and $e in E backslash B$ with $h_e (w_r^*(E)) < 0$. Then $w_r^*(E backslash {e}) = w_r^*(E)$.
]
#pf[
Write $E^- := E backslash {e}$, $v := w_r^*(E)$, $w := w_r^*(E^-)$. Since $P(E) subset.eq P(E^-)$, $delta^*(E) <= delta^*(E^-)$.

*Case $delta^*(E) < delta^*(E^-)$.* Then $delta(w) = delta^*(E^-) > delta^*(E)$, so $w in.not P(E)$ (else $delta^*(E)$ would not be maximal over $P(E)$); as $P(E) = P(E^-) inter {h_e <= 0}$, this forces $h_e (w) > 0$. With $h_e (v) < 0$ (hypothesis) and $h_e$ affine, the point $z(lambda) := (1-lambda) v + lambda w$ has $h_e (z(lambda))$ going from negative to positive, so some $lambda^* in (0,1)$ gives $h_e (z(lambda^*)) = 0$, hence $z(lambda^*) in P(E^-) inter {h_e <= 0} = P(E)$ (convexity of $P(E^-)$). Since $delta$ is affine, $delta(z(lambda^*)) = (1-lambda^*) delta^*(E) + lambda^* delta^*(E^-) > delta^*(E)$, contradicting maximality of $delta^*(E)$ over $P(E)$. So this case is impossible.

*Hence $delta^*(E) = delta^*(E^-) =: delta^*$.* Then $v, w in P_1(E^-)$ and, since $P_1(E) subset.eq P_1(E^-)$, $chevron.l r, w chevron.r >= chevron.l r, v chevron.r$ ($w$ maximises over the larger set $P_1(E^-)$).

Suppose $w != v$. If $chevron.l r, w chevron.r = chevron.l r, v chevron.r$, then $v$ also attains the maximum of $chevron.l r, dot chevron.r$ over $P_1(E^-)$, so by uniqueness of $w_r^*(E^-) = w$, we get $v = w$, a contradiction. So $chevron.l r, w chevron.r > chevron.l r, v chevron.r$ strictly. Then $w in.not P_1(E)$ (else it would beat the maximiser $v$ of $chevron.l r, dot chevron.r$ over $P_1(E)$); since $delta(w) = delta^*$, this means $w in.not P(E)$, hence again $h_e (w) > 0$. The same interpolation gives $lambda^* in (0,1)$ with $z(lambda^*) in P(E)$; as $delta(v) = delta(w) = delta^*$, $delta(z(lambda^*)) = delta^*$ too, so $z(lambda^*) in P_1(E)$, and
$ chevron.l r, z(lambda^*) chevron.r = (1-lambda^*) chevron.l r, v chevron.r + lambda^* chevron.l r, w chevron.r > chevron.l r, v chevron.r, $
contradicting $v$ maximising $chevron.l r, dot chevron.r$ over $P_1(E)$. Hence $w = v$.
]

== Termination with the generic order

#thm("Theorem 4 (finite termination and correctness, generic order).")[
Assume (A1) and $B subset.eq F_0$, and let $cal(N)$ be the Lebesgue-null set of Lemma 6. For every $r in.not cal(N)$: if the algorithm of Section 5 solves each master exactly to $w_r^*(F_t)$ (i.e. maximise $delta$ over $P(F_t)$, then maximise $chevron.l r, dot chevron.r$ on the resulting face), with exact tests $h_e = 0$ and $h_e > 0$, then it stops after at most $2^(m n - |B|)$ iterations, and the output $v_T$ equals $w_r^*([m] times [n])$. In particular $delta_T = max{delta : w in P_"full"}$ and $hat(pi)$ is optimal for the cost $c(A_T)$.

A single $r$ drawn once, before the run, from any probability distribution on $RR^N$ that assigns zero mass to every Lebesgue-null set (e.g. a Gaussian), avoids $cal(N)$ with probability $1$; $cal(N)$ does not depend on the run, so this one draw is valid for the whole algorithm.
]
#pf[
The proofs of Theorem 2 and Proposition 1 use $attach(succ, br: "lex")$ only through: (i) Lemma 4's "certifies" property, i.e. $v^*(E)$ beats every other point of $P(E)$, and (ii) Lemma 5 and Theorem 1 as black boxes. Property (i) is Lemma 7 for $w_r^*$, and (ii) is supplied by Lemma 8 and Theorem 3. Substituting these throughout the proofs of Theorem 2 and Proposition 1, verbatim, gives the claim.
]

*Cost.* This needs two LP solves per iteration (one for $delta$, one for $chevron.l r, dot chevron.r$ on the resulting face), against up to $N$ for full coordinate lex (Lemma 4) and one, unjustified, solve for an arbitrary maximiser of $delta$.

*Relation to Charnes' perturbation method.* A classical equivalent formulation of lexicographic optimisation solves a *single* LP with objective $delta + epsilon.alt chevron.l r, dot chevron.r$ for $epsilon.alt > 0$ small enough, rather than two separate solves. This is correct, but "small enough" depends on the data of each $P(E)$ visited, and that threshold is not computed here. The two-solve construction above avoids needing any such threshold. The perturbation and hysteresis rule used in the current implementation is a one-solve heuristic of this flavour, with a fixed, hand-chosen $epsilon.alt$; it is not shown to lie below the required threshold, and is not otherwise covered by this section.

= What is not proved

- *Tie-breaking, partially resolved (Section 6).* Full coordinate-wise lexicographic solving is proved (Lemma 4), and a cheaper two-solve-per-iteration alternative is now also proved (Theorem 4), for almost every fixed direction $r$. Two things remain open: (i) the null set $cal(N)$ of bad directions is shown to exist and to be Lebesgue-null, but is not computed, so there is no explicit numerical margin telling us how far a practical (float, seeded) $r$ sits from it; (ii) the *hysteresis-plus-fixed-perturbation* rule used in the current implementation (prune an edge only after two consecutive iterations of strict slack, combined with one fixed perturbed objective) is a different, empirical device. It is not shown to be equivalent to, or implied by, the construction of Section 6, and remains outside the proof.
- *No rate, no size bound.* $2^(m n - |B|)$ is only a finiteness bound. Nothing here shows that $|F_t|$ stays small (for example $<= m + n + d^2 - 2$).
- *Uniqueness of the inverse problem.* The output is a canonical solution (the lexicographic maximiser over the full problem). It is not claimed to be the only matrix making $hat(pi)$ optimal.

