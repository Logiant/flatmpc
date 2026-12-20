// BasisBuilder: per-active-set stable-basis primitives for GeneralSolver, computed on demand (host,
// or offline to generate a flash table, see gen_basis_table.cpp).
// H_S = W diag(Ls, Tc, Lu) W^-1: sign-function dichotomy (stable | centre | unstable), then
// the stable and unstable blocks are diagonalised (real 2x2 blocks for complex pairs), then W is
// J-structured (pairing_structure) so that W^-1 = Om^-1 W^T J needs no stored inverse (dense fallback otherwise).
#include "internal.hpp"

// Host/offline helper: needs the C++ standard library (std::complex). Compiled out where it is missing (AVR), so the
// solver tiers still build there; BasisBuilder is then unavailable (use a basis table, see gen_basis_table.cpp).
#if !defined(__has_include) || __has_include(<complex>)
#include <algorithm>
#include <complex>
#include <math.h>

namespace flatmpc {

namespace {

const double YMAX = 8.0;    // lift |y| / |u| above which a slow mode stays coupled in the centre
const double ZMAX = 12.0;   // ... if |Re lambda| T <= ZMAX (anchored at the arc start: growth <= e^ZMAX)

void mat_mul(const double* A, const double* B, double* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int l = 0; l < n; ++l) s += A[i * n + l] * B[l * n + j];
            C[i * n + j] = s;
        }
}

// matrix sign function (norm-scaled Newton); S in/out (n x n), W1, W2 scratch. Converged when the next iterate is at
// rounding (Higham, Functions of Matrices (5.44): step <= sqrt(n eps |S| / |S^-1|), quadratic convergence), or once a
// step stops shrinking after the previous one reached sqrt(fl), fl = n eps cond_1(S) the round-off floor of the step's
// inverse (noise of an ill-conditioned S: the checks after it decide). Iterations: unscaled Newton halves
// |lambda| down to 1 in at most DBL_MANT_DIG steps (cond < 1/eps, else the LU fails), then doubles the correct bits
// (6 > log2 53 steps)
bool sign_fn(double* S, int n, double* W1, double* W2) {
    double pr = HUGE_VAL, pf = 0.0;                    // previous relative step, sqrt of its floor
    for (int it = 0; it < DBL_MANT_DIG + 6; ++it) {
        for (int i = 0; i < n * n; ++i) W1[i] = S[i];
        for (int i = 0; i < n * n; ++i) W2[i] = 0.0;
        for (int i = 0; i < n; ++i) W2[i * n + i] = 1.0;
        if (!detail::lu_solve(W1, n, n, W2, n, n)) return false;           // W2 = S^-1
        double ns = 0.0, ni = 0.0;
        for (int j = 0; j < n; ++j) {
            double a = 0.0, b = 0.0;
            for (int i = 0; i < n; ++i) { a += fabs(S[i * n + j]); b += fabs(W2[i * n + j]); }
            ns = fmax(ns, a);
            ni = fmax(ni, b);
        }
        const double mu = sqrt(ni / ns);
        double dn = 0.0, sn = 0.0;
        for (int j = 0; j < n; ++j) {
            double a = 0.0, b = 0.0;
            for (int i = 0; i < n; ++i) {
                const double v = 0.5 * (mu * S[i * n + j] + W2[i * n + j] / mu);
                a += fabs(v - S[i * n + j]);
                b += fabs(v);
                S[i * n + j] = v;
            }
            dn = fmax(dn, a);
            sn = fmax(sn, b);
        }
        const double r = dn / sn, fl = n * DBL_EPSILON * ns * ni;
        if (dn <= sqrt(n * DBL_EPSILON * sn / ni) || (pr <= pf && r >= pr)) return true;
        pr = r;
        pf = sqrt(fl);
    }
    return false;
}

// Orthonormal basis of null(A) (A: k x k, row stride lda) by QR with column pivoting of A^T:
// A^T P = Qk R, columns r.. of Qk span null(A) (pivot norms <= tol from column r on). Returns r.
int null_basis(const double* A, int k, int lda, double tol, double* Qk, double* B) {
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) { B[i * k + j] = A[j * lda + i]; Qk[i * k + j] = (i == j) ? 1.0 : 0.0; }
    int r = 0;
    for (; r < k; ++r) {
        int piv = r;
        double bn = -1.0;
        for (int j = r; j < k; ++j) {
            double t = 0.0;
            for (int i = r; i < k; ++i) t += B[i * k + j] * B[i * k + j];
            if (t > bn) { bn = t; piv = j; }
        }
        if (sqrt(bn) <= tol) break;
        for (int i = 0; i < k; ++i) { const double t = B[i * k + r]; B[i * k + r] = B[i * k + piv]; B[i * k + piv] = t; }
        double v[N2], vv = 0.0;
        const double sg = sqrt(bn);
        for (int i = r; i < k; ++i) v[i] = B[i * k + r];
        v[r] -= (v[r] > 0) ? -sg : sg;
        for (int i = r; i < k; ++i) vv += v[i] * v[i];
        if (vv == 0.0) continue;
        for (int j = r; j < k; ++j) {
            double t = 0.0;
            for (int i = r; i < k; ++i) t += v[i] * B[i * k + j];
            t *= 2.0 / vv;
            for (int i = r; i < k; ++i) B[i * k + j] -= t * v[i];
        }
        for (int i = 0; i < k; ++i) {
            double t = 0.0;
            for (int l = r; l < k; ++l) t += Qk[i * k + l] * v[l];
            t *= 2.0 / vv;
            for (int l = r; l < k; ++l) Qk[i * k + l] -= t * v[l];
        }
    }
    return r;
}

// r columns spanning range(P) (n x n) by Gram-Schmidt with column pivoting -> Wb cols c0..
void range_basis(const double* P, int n, int r, double* Wb, int c0, double* Wk) {
    for (int i = 0; i < n * n; ++i) Wk[i] = P[i];
    for (int k = 0; k < r; ++k) {
        int best = -1;
        double bn = -1.0;
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += Wk[i * n + j] * Wk[i * n + j];
            if (s > bn) { bn = s; best = j; }
        }
        bn = sqrt(bn);
        double q[N2];
        for (int i = 0; i < n; ++i) q[i] = (bn > 0) ? Wk[i * n + best] / bn : 0.0;
        for (int pass = 0; pass < 2; ++pass)
            for (int kk = 0; kk < k; ++kk) {
                double s = 0.0;
                for (int i = 0; i < n; ++i) s += q[i] * Wb[i * n + c0 + kk];
                for (int i = 0; i < n; ++i) q[i] -= s * Wb[i * n + c0 + kk];
            }
        double qn = 0.0;
        for (int i = 0; i < n; ++i) qn += q[i] * q[i];
        qn = sqrt(qn);
        for (int i = 0; i < n; ++i) { q[i] /= qn; Wb[i * n + c0 + k] = q[i]; }
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += q[i] * Wk[i * n + j];
            for (int i = 0; i < n; ++i) Wk[i * n + j] -= s * q[i];
        }
    }
}

typedef std::complex<double> Complex;

// Complex Schur form A = Q H Q^* (k <= N2): Householder Hessenberg reduction, shifted QR
bool schur(const double* A, int k, Complex* H, Complex* Q) {
    Complex cs[N2], sn[N2];
    for (int i = 0; i < k * k; ++i) H[i] = A[i];
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) Q[i * k + j] = (i == j) ? 1.0 : 0.0;
    for (int c = 0; c + 2 < k; ++c) {                  // Householder Hessenberg reduction
        double nrm = 0.0;
        for (int r = c + 1; r < k; ++r) nrm += std::norm(H[r * k + c]);
        nrm = sqrt(nrm);
        if (nrm == 0.0) continue;
        Complex v[N2];
        const Complex x0 = H[(c + 1) * k + c];
        const Complex alpha = -(std::abs(x0) > 0 ? x0 / std::abs(x0) : Complex(1.0)) * nrm;
        double vv = 0.0;
        for (int r = c + 1; r < k; ++r) v[r] = H[r * k + c];
        v[c + 1] -= alpha;
        for (int r = c + 1; r < k; ++r) vv += std::norm(v[r]);
        if (vv == 0.0) continue;
        for (int j = 0; j < k; ++j) {                  // H = P H
            Complex s = 0.0;
            for (int r = c + 1; r < k; ++r) s += std::conj(v[r]) * H[r * k + j];
            s *= 2.0 / vv;
            for (int r = c + 1; r < k; ++r) H[r * k + j] -= v[r] * s;
        }
        for (int i = 0; i < k; ++i) {                  // H = H P, Q = Q P
            Complex s = 0.0, t = 0.0;
            for (int r = c + 1; r < k; ++r) { s += H[i * k + r] * v[r]; t += Q[i * k + r] * v[r]; }
            s *= 2.0 / vv;
            t *= 2.0 / vv;
            for (int r = c + 1; r < k; ++r) {
                H[i * k + r] -= s * std::conj(v[r]);
                Q[i * k + r] -= t * std::conj(v[r]);
            }
        }
    }
    int hi = k - 1, iter = 0;
    while (hi > 0) {
        int l = hi;
        while (l > 0 && std::abs(H[l * k + l - 1]) >
                            1e-16 * (std::abs(H[(l - 1) * k + l - 1]) + std::abs(H[l * k + l])))
            --l;
        if (l > 0) H[l * k + l - 1] = 0.0;
        if (l == hi) { --hi; iter = 0; continue; }
        if (++iter > 500) return false;
        const Complex a = H[(hi - 1) * k + hi - 1], b = H[(hi - 1) * k + hi], c = H[hi * k + hi - 1],
                 d = H[hi * k + hi];
        const Complex tr = a + d, disc = std::sqrt(tr * tr / 4.0 - (a * d - b * c));
        const Complex m1 = tr / 2.0 + disc, m2 = tr / 2.0 - disc;
        Complex mu = (std::abs(m1 - d) < std::abs(m2 - d)) ? m1 : m2;
        if (iter % 11 == 10) mu = d + 0.75 * std::abs(c);   // exceptional shift
        for (int i = l; i <= hi; ++i) H[i * k + i] -= mu;
        for (int j = l; j < hi; ++j) {                 // H - mu I = Q R (Givens)
            const Complex x = H[j * k + j], z = H[(j + 1) * k + j];
            const double r = sqrt(std::norm(x) + std::norm(z));
            const Complex cc = (r == 0) ? Complex(1.0) : x / r, ss = (r == 0) ? Complex(0.0) : z / r;
            for (int col = j; col < k; ++col) {
                const Complex u = H[j * k + col], w = H[(j + 1) * k + col];
                H[j * k + col] = std::conj(cc) * u + std::conj(ss) * w;
                H[(j + 1) * k + col] = -ss * u + cc * w;
            }
            cs[j] = cc;
            sn[j] = ss;
        }
        for (int j = l; j < hi; ++j) {                 // R Q + mu I
            const Complex cc = cs[j], ss = sn[j];
            const int rmax = (j + 2 < hi) ? j + 2 : hi;
            for (int row = 0; row <= rmax; ++row) {
                const Complex u = H[row * k + j], w = H[row * k + j + 1];
                H[row * k + j] = u * cc + w * ss;
                H[row * k + j + 1] = -u * std::conj(ss) + w * std::conj(cc);
            }
            for (int row = 0; row < k; ++row) {
                const Complex u = Q[row * k + j], w = Q[row * k + j + 1];
                Q[row * k + j] = u * cc + w * ss;
                Q[row * k + j + 1] = -u * std::conj(ss) + w * std::conj(cc);
            }
        }
        for (int i = l; i <= hi; ++i) H[i * k + i] += mu;
    }
    return true;
}

// Real modal form of A (k x k): A V = V L, L block diagonal with 1x1 blocks re[i] or 2x2 blocks
// [[re, im], [-im, re]] (im[i] = b, im[i+1] = -b). Complex Schur form by shifted QR on the
// Hessenberg matrix, eigenvectors by back substitution.
bool modal(const double* A, int k, double* V, double* re, double* im) {
    if (k == 0) return true;
    Complex H[MAXN * MAXN], Q[MAXN * MAXN], y[MAXN];
    if (!schur(A, k, H, Q)) return false;
    double sc = 0.0, an = 0.0;                         // max |lambda|, ||A||_inf
    for (int i = 0; i < k; ++i) {
        double r = 0.0;
        for (int j = 0; j < k; ++j) r += fabs(A[i * k + j]);
        an = fmax(an, r);
        sc = fmax(sc, std::abs(H[i * k + i]));
    }
    int col = 0;
    for (int e = 0; e < k; ++e) {
        const Complex lam = H[e * k + e];
        // real unless another eigenvalue is nearer conj(lam) than lam itself is (a real matrix's pairs are conjugate
        // to rounding; a real eigenvalue's imaginary part is rounding of any size)
        bool real = true;
        for (int j = 0; j < k && real; ++j)
            real = j == e || !(std::abs(H[j * k + j] - std::conj(lam)) < 2.0 * fabs(lam.imag()));
        if (!real && lam.imag() < 0.0) continue;       // the conjugate's partner is used
        for (int i = 0; i < k; ++i) y[i] = 0.0;
        y[e] = 1.0;
        for (int i = e - 1; i >= 0; --i) {
            Complex s = 0.0;
            for (int j = i + 1; j <= e; ++j) s += H[i * k + j] * y[j];
            Complex den = H[i * k + i] - lam;
            if (std::abs(den) < DBL_EPSILON * sc) den = DBL_EPSILON * sc;   // (LAPACK trevc: ulp |T|)
            y[i] = -s / den;
        }
        Complex v[MAXN], s2 = 0.0;
        double vn = 0.0;
        for (int i = 0; i < k; ++i) {
            v[i] = 0.0;
            for (int j = 0; j <= e; ++j) v[i] += Q[i * k + j] * y[j];
            vn += std::norm(v[i]);
        }
        vn = sqrt(vn);
        for (int i = 0; i < k; ++i) { v[i] /= vn; s2 += v[i] * v[i]; }
        if (real) {                                    // real: rotate onto the real axis
            int im0 = 0;
            for (int i = 1; i < k; ++i) if (std::abs(v[i]) > std::abs(v[im0])) im0 = i;
            const Complex ph = std::conj(v[im0]) / std::abs(v[im0]);
            if (col >= k) return false;
            for (int i = 0; i < k; ++i) V[i * k + col] = (v[i] * ph).real();
            re[col] = lam.real();
            im[col] = 0.0;
            ++col;
        } else {                                       // pair: x, y orthogonal (sum v_i^2 real)
            const Complex ph = (std::abs(s2) > 0) ? std::conj(std::sqrt(s2)) / std::abs(std::sqrt(s2)) : Complex(1.0);
            if (col + 1 >= k) return false;
            for (int i = 0; i < k; ++i) {
                const Complex w = v[i] * ph;
                V[i * k + col] = w.real();
                V[i * k + col + 1] = w.imag();
            }
            re[col] = re[col + 1] = lam.real();
            im[col] = lam.imag();
            im[col + 1] = -lam.imag();
            col += 2;
        }
    }
    if (col != k) return false;
    // check A V = V L
    double res = 0.0;
    for (int i = 0; i < k; ++i)
        for (int c = 0; c < k;) {
            const bool pair = im[c] != 0.0;
            for (int q = 0; q < (pair ? 2 : 1); ++q) {
                double av = 0.0;
                for (int j = 0; j < k; ++j) av += A[i * k + j] * V[j * k + c + q];
                double vl;
                if (!pair) vl = V[i * k + c] * re[c];
                else if (q == 0) vl = V[i * k + c] * re[c] - V[i * k + c + 1] * im[c];
                else vl = V[i * k + c] * im[c] + V[i * k + c + 1] * re[c];
                res = fmax(res, fabs(av - vl));
            }
            c += pair ? 2 : 1;
        }
    // unit columns: the Schur form's backward error and the residual's k-term sums, gamma_k (||A|| + |lambda|) each
    return res <= 2 * k * DBL_EPSILON * (an + sc);
}

// Om = W^T J W (n x n), J = [[0, I], [-I, 0]]
void omega(const double* W, int n, double* Om) {
    const int h = n / 2;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double t = 0.0;
            for (int l = 0; l < h; ++l) t += W[l * n + i] * W[(l + h) * n + j] - W[(l + h) * n + i] * W[l * n + j];
            Om[i * n + j] = t;
        }
}

// Om(i, j) of columns i, j
double omega_ij(const double* W, int n, int i, int j) {
    const int h = n / 2;
    double t = 0.0;
    for (int l = 0; l < h; ++l) t += W[l * n + i] * W[(l + h) * n + j] - W[(l + h) * n + i] * W[l * n + j];
    return t;
}

// W^-1 without storing it (SetBasis): H_S is Hamiltonian (J H symmetric), so Om = W^T J W satisfies
// Om T + T^T Om = 0 for an exact basis: a decoupled block couples only to the block at its mirror eigenvalue
// -lambda, the zero block E0 only to itself. W (and T's N) is made exactly so:
//  1. each stable decoupled block takes the block (unstable decoupled, or slow in the centre) whose eigenvalue
//     is nearest to its mirror, nearest first;
//  2. E0 (centre without slow modes): G block upper triangular in the staircase blocks (N' = G^-1 N G stays
//     strictly block upper triangular) with G^T Om_NN G a partner map. The pivots per block pair follow from the
//     Weyr numbers w_b (|block b|; chains of length L: w_{L-1} - w_L), with F_a = ker N^a, F_b^perp = range N^b:
//     rank Om(F_a, F_b) = dim F_a - sum_chains min(a, max(L - b, 0)). No rank decision; the largest entry pivots;
//  3. the rest of Om (off the pattern: round-off and near-degenerate modes) is removed by W <- W (I + C),
//     C = -1/2 P^-1 E (P the pattern part, E the rest), to first order per step, until E stops halving;
//  4. each pair is normalised to Om(x, y) = 1 (the y column scaled; a complex block by its 2 x 2 Om block).
// Columns left without a partner form the group, with Gi = Om_gg^-1. The result is kept if Om off the pattern is
// at its evaluation round-off (step 3 can stall at O(1) for near-repeated eigenvalues) and the modal residual
// |Hb Wb - Wb T| is at most the input's res0 plus its own evaluation round-off; else W and T stay as built and
// the group is every column (Gi = Om^-1). partner[i] = +-(partner + 1) with eta_i = +-(W^T J z)_partner, 0: group.
bool pairing_structure(double* W, double* V, int n, int ns, int nc, int nz, int ni, const int* blk, const double* re,
             const double* im, const double* Hb, const double* dsc, double res0, int8_t* pj, double* Gi) {
    static double W0[N2 * N2], V0[N2 * N2], Om[N2 * N2], P[N2 * N2], C[N2 * N2], M[N2 * N2], G[N2 * N2];
    const int s1 = ns + nc;
    for (int i = 0; i < n * n; ++i) { W0[i] = W[i]; V0[i] = V[i]; }
    int part[N2];
    for (int i = 0; i < n; ++i) part[i] = -1;
    // 1. mirror pairs of the decoupled blocks
    int bst[N2], nbk = 0;
    bool used[N2];
    for (int c = 0; c < n;) {
        if (c >= ns && c < ns + nz) { c = ns + nz; continue; }
        bst[nbk] = c;
        used[nbk++] = false;
        c += (im[c] != 0.0) ? 2 : 1;
    }
    for (;;) {
        int ba = -1, bb = -1;
        double bd = HUGE_VAL;
        for (int a = 0; a < nbk; ++a) {
            const int ca = bst[a];
            if (used[a] || ca >= ns) continue;
            for (int b = 0; b < nbk; ++b) {
                const int cb = bst[b];
                if (used[b] || cb < ns || (im[ca] != 0.0) != (im[cb] != 0.0)) continue;
                const double d = fabs(re[ca] + re[cb]) + fabs(fabs(im[ca]) - fabs(im[cb]));
                if (d < bd) { bd = d; ba = a; bb = b; }
            }
        }
        if (ba < 0) break;
        used[ba] = used[bb] = true;
        if (bst[bb] < s1) continue;                    // mirrored by a slow mode: group
        for (int q = 0; q < ((im[bst[ba]] != 0.0) ? 2 : 1); ++q) {
            part[bst[ba] + q] = bst[bb] + q;
            part[bst[bb] + q] = bst[ba] + q;
        }
    }
    // 2. E0
    if (nz > 0 && nc == nz) {
        int w[N2 + 1], bof[N2];
        bool ok = true;
        for (int b = 0; b < ni; ++b) {
            w[b] = blk[b + 1] - blk[b];
            for (int i = blk[b]; i < blk[b + 1]; ++i) bof[i] = b;
            if (b > 0 && w[b] > w[b - 1]) ok = false;
        }
        w[ni] = 0;
        auto R = [&](int a, int b) {
            int r = blk[a];
            for (int L = 1; L <= ni; ++L) r -= (w[L - 1] - w[L]) * std::min(a, std::max(L - b, 0));
            return r;
        };
        for (int i = 0; i < nz * nz; ++i) G[i] = 0.0;
        for (int i = 0; i < nz; ++i) G[i * nz + i] = 1.0;
        bool rem[N2];
        for (int i = 0; i < nz; ++i) rem[i] = true;
        double ox[N2], oy[N2];
        for (int a = 0; ok && a < ni; ++a)
            for (int b = a; ok && b < ni; ++b) {
                int cnt = R(a + 1, b + 1) - R(a, b + 1) - R(a + 1, b) + R(a, b);
                if (cnt < 0 || (a == b && cnt % 2)) { ok = false; break; }
                if (a == b) cnt /= 2;
                while (ok && cnt--) {
                    int x = -1, y = -1;
                    double best = 0.0;
                    for (int i = blk[a]; i < blk[a + 1]; ++i)
                        for (int j = blk[b]; j < blk[b + 1]; ++j) {
                            if (!rem[i] || !rem[j] || i == j) continue;
                            const double o = fabs(omega_ij(W, n, ns + i, ns + j));
                            if (o > best) { best = o; x = i; y = j; }
                        }
                    if (x < 0) { ok = false; break; }
                    const double d = omega_ij(W, n, ns + x, ns + y);
                    for (int z = 0; z < nz; ++z)
                        if (rem[z] && z != x && z != y) { ox[z] = omega_ij(W, n, ns + z, ns + x); oy[z] = omega_ij(W, n, ns + z, ns + y); }
                    for (int z = 0; z < nz; ++z) {             // Om(z, x) = Om(z, y) = 0 (y only into blocks >= b)
                        if (!rem[z] || z == x || z == y) continue;
                        const double cx = oy[z] / d, cy = (bof[z] >= b) ? -ox[z] / d : 0.0;
                        for (int l = 0; l < n; ++l) W[l * n + ns + z] -= cx * W[l * n + ns + x] + cy * W[l * n + ns + y];
                        for (int l = 0; l < nz; ++l) G[l * nz + z] -= cx * G[l * nz + x] + cy * G[l * nz + y];
                    }
                    for (int l = 0; l < n; ++l) W[l * n + ns + y] /= d;   // Om(x, y) = 1
                    for (int l = 0; l < nz; ++l) G[l * nz + y] /= d;
                    rem[x] = rem[y] = false;
                    part[ns + x] = ns + y;
                    part[ns + y] = ns + x;
                }
            }
        for (int i = 0; ok && i < nz; ++i) ok = !rem[i];
        if (ok) {                                      // N' = G^-1 N G, its zero blocks exact
            for (int i = 0; i < nz; ++i)
                for (int j = 0; j < nz; ++j) {
                    double t = 0.0;
                    for (int l = 0; l < nz; ++l) t += V[(ns + i) * n + ns + l] * G[l * nz + j];
                    C[i * nz + j] = t;
                }
            for (int i = 0; i < nz * nz; ++i) M[i] = G[i];
            ok = detail::lu_solve(M, nz, nz, C, nz, nz);
            for (int i = 0; ok && i < nz; ++i)
                for (int j = 0; j < nz; ++j) V[(ns + i) * n + ns + j] = (bof[i] >= bof[j]) ? 0.0 : C[i * nz + j];
        }
        if (!ok) {                                     // E0 stays in the group
            for (int i = 0; i < n * n; ++i) { W[i] = W0[i]; V[i] = V0[i]; }
            for (int i = ns; i < s1; ++i) part[i] = -1;
        }
    }
    bool keep = true;
    // 3. J-orthogonalise to the pattern
    auto pattern = [&](int i, int j) {                 // partner block (complex: both columns), or group x group
        if (part[i] < 0) return part[j] < 0;
        const int y = part[i], k = (im[i] != 0.0) ? 2 : 1;
        const int y0 = (k == 2 && im[y] < 0.0) ? y - 1 : y;   // im: +b on a pair's first column, -b on its second
        return j >= y0 && j < y0 + k;
    };
    double prev = HUGE_VAL;
    for (int it = 0; keep && it < 60; ++it) {
        omega(W, n, Om);
        double cs[N2], e = 0.0;
        for (int j = 0; j < n; ++j) {
            double q = 0.0;
            for (int i = 0; i < n; ++i) q += W[i * n + j] * W[i * n + j];
            cs[j] = sqrt(q);
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const bool on = pattern(i, j);
                P[i * n + j] = on ? Om[i * n + j] : 0.0;
                C[i * n + j] = on ? 0.0 : -0.5 * Om[i * n + j];
                if (!on) e = fmax(e, fabs(Om[i * n + j]) / (cs[i] * cs[j]));
            }
        if (e == 0.0 || e > 0.5 * prev) break;         // round-off floor
        prev = e;
        if (!detail::lu_solve(P, n, n, C, n, n)) { keep = false; break; }
        mat_mul(W, C, M, n);
        for (int i = 0; i < n * n; ++i) W[i] += M[i];
    }
    // 4. normalise the pairs: Om(x, y) = 1
    for (int x = 0; keep && x < n; ++x) {
        const int y = part[x];
        if (y < x) continue;
        if (x < ns && im[x] != 0.0) {                  // complex block (x, x+1) | (y, y+1): U <- U Om(X, U)^-1
            const double m00 = omega_ij(W, n, x, y), m01 = omega_ij(W, n, x, y + 1), m10 = omega_ij(W, n, x + 1, y),
                         m11 = omega_ij(W, n, x + 1, y + 1), det = m00 * m11 - m01 * m10;
            for (int l = 0; l < n; ++l) {
                const double u0 = W[l * n + y], u1 = W[l * n + y + 1];
                W[l * n + y] = (u0 * m11 - u1 * m10) / det;
                W[l * n + y + 1] = (u1 * m00 - u0 * m01) / det;
            }
            ++x;
            continue;
        }
        const double d = omega_ij(W, n, x, y);              // column y / d: T <- D^-1 T D
        for (int l = 0; l < n; ++l) { W[l * n + y] /= d; V[l * n + y] /= d; V[y * n + l] *= d; }
    }
    // the group and its inverse
    int gi[N2], ng = 0;
    for (int i = 0; i < n; ++i) if (keep && part[i] < 0) gi[ng++] = i;
    if (keep) {
        omega(W, n, Om);
        // off-pattern Om must be its own evaluation round-off: |fl(Om_ij) - Om_ij| <= gamma_n |w_i| |w_j|
        // (n-term sums, Cauchy-Schwarz; EPS = 2u). Anything larger is a real coupling the pattern inverse ignores.
        double cs[N2];
        for (int j = 0; j < n; ++j) {
            double q = 0.0;
            for (int i = 0; i < n; ++i) q += W[i * n + j] * W[i * n + j];
            cs[j] = sqrt(q);
        }
        for (int i = 0; keep && i < n; ++i)
            for (int j = 0; keep && j < n; ++j)
                keep = pattern(i, j) || fabs(Om[i * n + j]) <= 0.5 * n * detail::EPS * cs[i] * cs[j];
    }
    if (keep) {
        for (int r = 0; r < ng; ++r)
            for (int c = 0; c < ng; ++c) { P[r * ng + c] = Om[gi[r] * n + gi[c]]; Gi[r * ng + c] = (r == c) ? 1.0 : 0.0; }
        keep = ng == 0 || detail::lu_solve(P, ng, ng, Gi, ng, ng);
    }
    if (keep) {                                        // modal residual: at most res0 + its round-off
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) C[i * n + j] = W[i * n + j] / dsc[i];
        double res = 0.0, fl = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double r = 0.0, a = 0.0;
                for (int l = 0; l < n; ++l) {
                    r += Hb[i * n + l] * C[l * n + j] - C[i * n + l] * V[l * n + j];
                    a += fabs(Hb[i * n + l] * C[l * n + j]) + fabs(C[i * n + l] * V[l * n + j]);
                }
                res = fmax(res, fabs(r));
                fl = fmax(fl, a);
            }
        keep = res <= res0 + n * detail::EPS * fl;         // gamma_2n (EPS = 2u): the 2n-term sums of the residual
    }
    if (!keep) {
        for (int i = 0; i < n * n; ++i) { W[i] = W0[i]; V[i] = V0[i]; }
        for (int i = 0; i < n; ++i) part[i] = -1;
        omega(W, n, P);
        for (int i = 0; i < n * n; ++i) Gi[i] = 0.0;
        for (int i = 0; i < n; ++i) Gi[i * n + i] = 1.0;
        if (!detail::lu_solve(P, n, n, Gi, n, n)) return false;
    }
    for (int i = 0; i < n; ++i) pj[i] = (int8_t)((part[i] < 0) ? 0 : (part[i] > i) ? -(part[i] + 1) : part[i] + 1);
    return true;
}

}  // namespace

const SetBasis* BasisBuilder::get(uint16_t S) {
    S = basis_key(S);
    for (int i = 0; i < n_; ++i)
        if (bases_[i].S == S) return &bases_[i];
    for (int i = 0; i < num_bad_; ++i)                    // failed builds are not retried
        if (bad_keys_[i] == S) return nullptr;
    // slow: only when the plain stable | unstable split fails (eigenvalues the sign function cannot part from the axis)
    if (solver_ && n_ < MAXSETS && (build(S, n_, false) || build(S, n_, true))) return &bases_[n_++];
    if (num_bad_ < MAXSETS) bad_keys_[num_bad_++] = S;
    return nullptr;
}

// H_S (balanced) = Q [[N, X], [0, H22]] Q^T: the staircase (repeated null spaces) splits off the
// exactly nilpotent part N of the zero eigenvalues (saturated channels: index <= 2 MAXK). The sign function
// splits H22 into stable and unstable parts (slow: and a slow block near the axis, kept in the centre),
// which are diagonalised (real 2x2 blocks for pairs). Each modal vector u (H22 u = u Lam) is lifted
// to [y; u] with N y - y Lam = -X u, y = sum_j N^j X u Lam^-(j+1) (a finite sum: N^ni = 0).
bool BasisBuilder::build(uint16_t S, int slot, bool slow) {
    static double H[N2 * N2], A[N2 * N2], Q[N2 * N2], Qk[N2 * N2], Pu[N2 * N2], Ps[N2 * N2],
        M4[N2 * N2], M5[N2 * N2], Wb[N2 * N2], Wk[N2 * N2], V[N2 * N2], H2[N2 * N2], Pw[N2 * N2];
    const int n = solver_->n2();
    if (!solver_->hmat(S, H)) return false;
    double dsc[N2];                                    // balancing: Hb = D^-1 H D
    for (int i = 0; i < n; ++i) dsc[i] = 1.0;
    for (int sweep = 0; sweep < 30; ++sweep) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            double c = 0.0, r = 0.0;
            for (int k = 0; k < n; ++k)
                if (k != i) { c += fabs(H[k * n + i]); r += fabs(H[i * n + k]); }
            if (c == 0.0 || r == 0.0) continue;
            double f = 1.0;
            const double s0 = c + r;
            while (c < r / 2) { c *= 2; r /= 2; f *= 2; }
            while (c >= r * 2) { c /= 2; r *= 2; f /= 2; }
            if (f != 1.0 && c + r < 0.95 * s0) {
                dsc[i] *= f;
                for (int k = 0; k < n; ++k) { H[k * n + i] *= f; H[i * n + k] /= f; }
                changed = true;
            }
        }
        if (!changed) break;
    }
    double hn = 0.0;                                   // ||Hb||_1
    for (int j = 0; j < n; ++j) {
        double c = 0.0;
        for (int i = 0; i < n; ++i) c += fabs(H[i * n + j]);
        hn = fmax(hn, c);
    }
    // staircase: A = Q^T Hb Q, block b (columns blk[b] .. blk[b+1]) = null space of the trailing block
    for (int i = 0; i < n * n; ++i) { A[i] = H[i]; Q[i] = 0.0; }
    for (int i = 0; i < n; ++i) Q[i * n + i] = 1.0;
    int p = 0, ni = 0, blk[N2 + 1];
    blk[0] = 0;
    while (p < n) {
        // a pivot is zero when within the staircase's own round-off (n-term sums of orthogonal transforms of all of Hb)
        const int k = n - p, r = null_basis(A + p * n + p, k, n, n * DBL_EPSILON * hn, Qk, Wk);
        if (r == k) break;
        for (int i = 0; i < k; ++i)                    // G: null vectors first
            for (int j = 0; j < k; ++j) M4[i * k + j] = Qk[i * k + ((j < k - r) ? r + j : j - (k - r))];
        for (int i = 0; i < n; ++i) {                  // A <- A G, Q <- Q G (columns p..)
            double ta[N2], tq[N2];
            for (int j = 0; j < k; ++j) {
                double sa = 0.0, sq = 0.0;
                for (int l = 0; l < k; ++l) {
                    sa += A[i * n + p + l] * M4[l * k + j];
                    sq += Q[i * n + p + l] * M4[l * k + j];
                }
                ta[j] = sa;
                tq[j] = sq;
            }
            for (int j = 0; j < k; ++j) { A[i * n + p + j] = ta[j]; Q[i * n + p + j] = tq[j]; }
        }
        for (int j = 0; j < n; ++j) {                  // A <- G^T A (rows p..)
            double t[N2];
            for (int i = 0; i < k; ++i) {
                double s = 0.0;
                for (int l = 0; l < k; ++l) s += M4[l * k + i] * A[(p + l) * n + j];
                t[i] = s;
            }
            for (int i = 0; i < k; ++i) A[(p + i) * n + j] = t[i];
        }
        p += k - r;
        blk[++ni] = p;
    }
    if (ni + 1 > NPOLY) return false;
    double err = 0.0;                                  // exact structure: zero what the staircase made
    for (int b = 0; b < ni; ++b)                       // round-off (block b's own and later rows)
        for (int j = blk[b]; j < blk[b + 1]; ++j)
            for (int i = blk[b]; i < n; ++i) { err = fmax(err, fabs(A[i * n + j])); A[i * n + j] = 0.0; }
    if (err > n * DBL_EPSILON * hn) return false;
    // H22 = A[p.., p..]: stable | slow | unstable. With slow (the plain split failed: eigenvalues the sign function
    // cannot part from the imaginary axis), the |Re lambda| below the widest gap go to the centre (exact by their modal
    // series, GeneralSolver's phi_funcs), as far as the centre takes them: NSD dimensions, |Re lambda| T <= ZMAX. The sign function
    // of H22 -+ c I, c mid-gap (the best separated split), parts only what lies outside.
    const int k = n - p;
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) H2[i * k + j] = A[(p + i) * n + p + j];
    int ns = 0, nu = 0, nw = 0;
    if (k > 0) {
        static std::complex<double> Hs[N2 * N2], Qs[N2 * N2];
        if (slow && !schur(H2, k, Hs, Qs)) return false;
        double x[N2 + 1], c = 0.0, gap = 0.0;
        for (int i = 0; slow && i < k; ++i) x[i] = fabs(Hs[i * k + i].real());
        if (slow) std::sort(x, x + k);
        x[k] = HUGE_VAL;
        for (int j = 1; slow && j <= k && j <= NSD && x[j - 1] * solver_->horizon() <= ZMAX; ++j)
            if (x[j] - x[j - 1] > gap) { gap = x[j] - x[j - 1]; nw = j; c = (j == k) ? 0.0 : 0.5 * (x[j - 1] + x[j]); }
        if (slow && nw == 0) return false;
        for (int i = 0; i < k * k; ++i) Pu[i] = Ps[i] = H2[i];
        for (int i = 0; i < k; ++i) { Pu[i * k + i] -= c; Ps[i * k + i] += c; }
        if (nw == k)                                   // all slow: Pu = Ps = 0
            for (int i = 0; i < k * k; ++i) { Pu[i] = (i % (k + 1)) ? 0.0 : -1.0; Ps[i] = -Pu[i]; }
        else if (!sign_fn(Pu, k, M4, M5)) return false;
        else if (nw == 0) for (int i = 0; i < k * k; ++i) Ps[i] = Pu[i];
        else if (!sign_fn(Ps, k, M4, M5)) return false;
        double tu = 0.0, ts = 0.0;                     // Pu = (I + sign(H - cI)) / 2, Ps = (I - sign(H + cI)) / 2
        for (int i = 0; i < k * k; ++i) { Pw[i] = 0.5 * (Ps[i] - Pu[i]); Pu[i] *= 0.5; Ps[i] *= -0.5; }
        for (int i = 0; i < k; ++i) { Pu[i * k + i] += 0.5; Ps[i * k + i] += 0.5; tu += Pu[i * k + i]; ts += Ps[i * k + i]; }
        // ranks: the nearest integers (unambiguous within 1/2; the invariance and final checks decide the rest)
        if (!(fabs(tu - floor(tu + 0.5)) < 0.5 && fabs(ts - floor(ts + 0.5)) < 0.5)) return false;
        nu = (int)floor(tu + 0.5);
        ns = (int)floor(ts + 0.5);
        if (ns + nu + nw != k) return false;
        double h2 = 0.0;
        for (int i = 0; i < k * k; ++i) h2 = fmax(h2, fabs(H2[i]));
        for (int w = 0; w < 3; ++w) {                  // invariance residual (I - P) H P
            const double* P = (w == 2) ? Pw : w ? Ps : Pu;
            mat_mul(H2, P, M4, k);
            mat_mul(P, M4, M5, k);
            double res = 0.0, pn = 1.0;
            for (int i = 0; i < k * k; ++i) res = fmax(res, fabs(M4[i] - M5[i]));
            for (int i = 0; i < k; ++i) {
                double r = 0.0;
                for (int j = 0; j < k; ++j) r += fabs(P[i * k + j]);
                pn = fmax(pn, r);
            }
            // the two k-term products' round-off: gamma_k |H| |P| + gamma_k |P| |H P|, |H| <= k h2 (rows), |P| <= pn
            if (res > 2 * k * k * DBL_EPSILON * h2 * pn * pn) return false;
        }
        range_basis(Ps, k, ns, Wb, 0, Wk);
        range_basis(Pw, k, nw, Wb, ns, Wk);
        range_basis(Pu, k, nu, Wb, ns + nw, Wk);
        mat_mul(H2, Wb, M5, k);                           // T2 = Wb^-1 H22 Wb
        for (int i = 0; i < k * k; ++i) M4[i] = Wb[i];
        if (!detail::lu_solve(M4, k, k, M5, k, k)) return false;
    }
    // modal blocks of H22: columns of U = Wb diag(Vs, Vw, Vu) (k x k), eigenvalues rk/ik
    double rk[N2], ik[N2];
    for (int i = 0; i < k * k; ++i) V[i] = 0.0;
    const int off[3] = {0, ns, ns + nw}, sz[3] = {ns, nw, nu};
    for (int b = 0; b < 3; ++b) {
        const int kb = sz[b], o = off[b];
        double Ab[MAXN * MAXN], Vb[MAXN * MAXN];
        if (kb > MAXN) return false;
        for (int i = 0; i < kb; ++i)
            for (int j = 0; j < kb; ++j) Ab[i * kb + j] = M5[(o + i) * k + o + j];
        if (!modal(Ab, kb, Vb, rk + o, ik + o)) return false;
        for (int i = 0; i < kb; ++i)
            for (int j = 0; j < kb; ++j) V[(o + i) * k + o + j] = Vb[i * kb + j];
    }
    mat_mul(Wb, V, M4, k);                                // U (k x k)
    // per modal block: X u (XU) and the lift y (Y, p x k): t = (N^it X u) Lam^-(it+1), y = sum t
    static double XU[N2 * N2], Y[N2 * N2];
    double lift[N2];
    for (int c = 0; c < k;) {
        const int w = (ik[c] != 0.0) ? 2 : 1;
        double t[2][N2], u2[2][N2];
        const double a = rk[c], bi = ik[c], d = a * a + bi * bi;
        for (int q = 0; q < w; ++q)
            for (int i = 0; i < p; ++i) {
                double s = 0.0;
                for (int l = 0; l < k; ++l) s += A[i * n + p + l] * M4[l * k + c + q];
                XU[i * k + c + q] = u2[q][i] = s;
                Y[i * k + c + q] = 0.0;
            }
        for (int it = 0; it < ni; ++it) {
            if (it > 0)
                for (int q = 0; q < w; ++q)
                    for (int i = 0; i < p; ++i) {
                        double s = 0.0;
                        for (int l = 0; l < p; ++l) s += A[i * n + l] * t[q][l];
                        u2[q][i] = s;
                    }
            for (int i = 0; i < p; ++i) {
                if (w == 1) t[0][i] = u2[0][i] / a;
                else {                                 // [t0 t1] Lam^-1, Lam = [[a, b], [-b, a]]
                    t[0][i] = (u2[0][i] * a + u2[1][i] * bi) / d;
                    t[1][i] = (u2[1][i] * a - u2[0][i] * bi) / d;
                }
                for (int q = 0; q < w; ++q) Y[i * k + c + q] += t[q][i];
            }
        }
        double yn = 0.0, un = 0.0;
        for (int q = 0; q < w; ++q) {
            for (int i = 0; i < p; ++i) yn = fmax(yn, fabs(Y[i * k + c + q]));
            for (int i = 0; i < k; ++i) un = fmax(un, fabs(M4[i * k + c + q]));
        }
        // a large lift (slow mode close to the zero block: ill-conditioned eigenvectors) keeps the
        // mode coupled to N in the centre, if its exponential stays moderate over the horizon
        lift[c] = (yn > YMAX * un && fabs(a) * solver_->horizon() <= ZMAX) ? yn / un : 0.0;
        if (c >= ns && c < ns + nw) lift[c] = HUGE_VAL;   // the slow block: in the centre, first
        if (w == 2) lift[c + 1] = -1.0;
        c += w;
    }
    int r = 0;                                         // up to NSD slow dimensions, largest lifts first
    for (;;) {
        int best = -1;
        for (int c = 0; c < k; ++c)
            if (lift[c] > 0.0 && (best < 0 || lift[c] > lift[best])) best = c;
        if (best < 0) break;
        const int w = (ik[best] != 0.0) ? 2 : 1;
        if (r + w > NSD) { lift[best] = 0.0; continue; }
        lift[best] = -2.0;                             // -2: slow (both columns of a pair)
        if (w == 2) lift[best + 1] = -2.0;
        r += w;
    }
    // final columns: stable decoupled | N (p) | slow (r) | unstable decoupled
    const int nc = p + r;
    int col[N2], fc = 0;                               // col[c]: final column of H22 column c
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 1) fc += p;
        for (int c = 0; c < k;) {
            const int w = (ik[c] != 0.0) ? 2 : 1;
            const bool slow = lift[c] == -2.0, stable = c < ns;
            if ((pass == 0 && !slow && stable) || (pass == 1 && slow) || (pass == 2 && !slow && !stable))
                for (int q = 0; q < w; ++q) col[c + q] = fc++;
            c += w;
        }
    }
    int nsd = 0;
    for (int c = 0; c < ns; ++c) nsd += lift[c] != -2.0;
    double* re = re_[slot];
    double* im = im_[slot];
    double* Tc = Tc_[slot];
    for (int i = 0; i < n; ++i) re[i] = im[i] = 0.0;
    for (int i = 0; i < n * n; ++i) { Wk[i] = 0.0; V[i] = 0.0; }   // Wa (A coordinates), T (n x n)
    for (int j = 0; j < p; ++j) {
        Wk[j * n + nsd + j] = 1.0;
        for (int l = 0; l < p; ++l) V[(nsd + l) * n + nsd + j] = A[l * n + j];
    }
    for (int c = 0; c < k; ++c) {
        const int f = col[c];
        const bool slow = lift[c] == -2.0;
        re[f] = rk[c];
        im[f] = ik[c];
        for (int i = 0; i < k; ++i) Wk[(p + i) * n + f] = M4[i * k + c];
        if (slow)
            for (int i = 0; i < p; ++i) V[(nsd + i) * n + f] = XU[i * k + c];   // coupling X u
        else
            for (int i = 0; i < p; ++i) Wk[i * n + f] = Y[i * k + c];          // lift
    }
    for (int c = 0; c < k;) {                          // modal blocks of T
        const int f = col[c];
        V[f * n + f] = rk[c];
        if (ik[c] == 0.0) { ++c; continue; }
        V[f * n + f + 1] = ik[c];
        V[(f + 1) * n + f] = -ik[c];
        V[(f + 1) * n + f + 1] = rk[c];
        c += 2;
    }
    double* W = W_[slot];
    mat_mul(Q, Wk, Wb, n);                                // W = D Q Wa
    double res = 0.0;
    {   // check Hb (Q Wa) = (Q Wa) T
        mat_mul(H, Wb, M5, n);
        mat_mul(Wb, V, M4, n);
        for (int i = 0; i < n * n; ++i) res = fmax(res, fabs(M5[i] - M4[i]));
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) W[i * n + j] = dsc[i] * Wb[i * n + j];
    if (!pairing_structure(W, V, n, nsd, nc, p, ni, blk, re, im, H, dsc, res, partner_[slot], Gi_[slot])) return false;
    // costate rows: H W - W T, integrated over the time it acts (decoupled columns min(T, 1/|Re lambda|); centre
    // columns, coupled to the chains, T), relative to the row's own size: recorded (SetBasis::cerr), not a rejection.
    // Each plan's costate is checked against its own state instead (GeneralSolver::costate_gap): a row 1e-6 of its column carries
    // errors no plan feels, while a row a plan uses (1 % off once: J 326.71 vs 326.81) is caught there.
    double cerr = 0.0;
    for (int i = n / 2; i < n; ++i) {
        double e = 0.0, w = 0.0;
        for (int j = 0; j < n; ++j) {
            double r = 0.0;
            for (int l = 0; l < n; ++l) r += H[i * n + l] * W[l * n + j] / dsc[l] - W[i * n + l] * V[l * n + j] / dsc[i];
            const bool centre = j >= nsd && j < nsd + nc;
            e = fmax(e, fabs(r) * (centre ? solver_->horizon() : fmin(solver_->horizon(), 1.0 / fabs(re[j]))));
            w = fmax(w, fabs(W[i * n + j] / dsc[i]));
        }
        cerr = fmax(cerr, e / w);
    }
    double* cs = cs_[slot];                            // column norms: stored x is scaled by them
    for (int j = 0; j < n; ++j) {
        double q = 0.0;
        for (int i = 0; i < n; ++i) q += W[i * n + j] * W[i * n + j];
        cs[j] = sqrt(q);
    }
    double tcn = 0.0;
    for (int i = 0; i < nc; ++i) {
        double s = 0.0;
        for (int j = 0; j < nc; ++j) {
            Tc[i * nc + j] = V[(nsd + i) * n + nsd + j];
            s += fabs(Tc[i * nc + j]);
        }
        tcn = fmax(tcn, s);
    }
    SetBasis& b = bases_[slot];
    b.S = S;
    b.ns = (uint8_t)nsd;
    b.nc = (uint8_t)nc;
    b.nz = (uint8_t)p;
    b.ni = (uint8_t)ni;
    b.tc_norm = tcn;
    b.costate_error = cerr;
    b.W = W;
    b.partner = partner_[slot];
    b.Gi = Gi_[slot];
    b.re = re;
    b.im = im;
    b.Tc = Tc;
    b.cs = cs;
    b.refine_inverse = 0;
    b.refine_inverse = needs_refinement(b, n) ? 1 : 0;
    b.hash = solver_->phash();
    return true;
}

}  // namespace flatmpc

#endif  // <complex> available
