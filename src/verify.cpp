// Self-consistency test: for random sequences the DP optimum must equal the
// energy of its own traceback structure re-scored by the energy model.
#include "ribossfold.h"
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(42);
    const char* B = "ACGU";
    std::uniform_int_distribution<int> d(0, 3);
    int fails = 0, tot = 0;
    for (int L : {20, 35, 50, 80, 120, 200}) {
        for (int t = 0; t < 40; ++t) {
            std::string s;
            for (int i = 0; i < L; ++i) {
                s += B[d(rng)];
            }
            ribossfold::RibossFold f;
            int e = f.fold(s);
            std::string db = f.traceback(e);
            int e2 = f.em.evalStructure(db); // re-score the traceback
            tot++;
            if (e != e2) {
                if (fails < 8) {
                    printf("MISMATCH L=%d dp=%d eval=%d\n%s\n%s\n", L, e, e2, s.c_str(),
                           db.c_str());
                }
                fails++;
            }
        }
    }
    printf("verify: %d/%d consistent (%d mismatches)\n", tot - fails, tot, fails);

    // local folding
    int lt = 0, lf = 0, cooptimal = 0;
    for (int L : {20, 35, 50, 80, 120, 200}) {
        for (int t = 0; t < 40; ++t) {
            std::string s;
            for (int i = 0; i < L; ++i) {
                s += B[d(rng)];
            }
            ribossfold::RibossFold f;
            int global = f.fold(s);
            std::string gdb = f.traceback(global);

            for (int span : {10, 30, 60, L}) {
                int mfe = 0;
                std::vector<ribossfold::RibossFold::LocalHit> h = f.foldLocal(s, span, &mfe);
                ++lt;
                // unrestricted span reproduces the global MFE exactly
                if (span >= L && mfe != global) {
                    ++lf;
                    printf("LOCAL f3[0]=%d != global=%d (L=%d span=%d)\n%s\n", mfe, global, L,
                           span, s.c_str());
                    continue;
                }
                // each component re-scores to its reported energy
                bool bad = false;
                for (size_t k = 0; k < h.size(); ++k) {
                    std::vector<int> pr(f.n, -1);
                    std::vector<int> st;
                    for (int p = 0; p < (int)h[k].structure.size(); ++p) {
                        char c = h[k].structure[p];
                        if (c == '(') {
                            st.push_back(h[k].start + p);
                        } else if (c == ')') {
                            pr[st.back()] = h[k].start + p;
                            pr[h[k].start + p] = st.back();
                            st.pop_back();
                        }
                    }
                    int e = f.em.getVvalRegion(pr, h[k].start, h[k].end, false) +
                            f.em.extStem(h[k].start, h[k].end);
                    if (e != h[k].energy) {
                        bad = true;
                        printf("LOCAL rescore %d != reported %d at (%d,%d) span=%d\n%s\n", e,
                               h[k].energy, h[k].start, h[k].end, span, s.c_str());
                    }
                }
                if (bad) {
                    ++lf;
                    continue;
                }
                // the f3 argmin chain from 0 rebuilds the global structure
                if (span >= L) {
                    std::string chain(f.n, '.');
                    int sum = 0;
                    for (int i = 0; i < f.n;) {
                        if (f.f3[i] >= f.f3[i + 1] || f.f3arg[i] < 0) {
                            ++i;
                            continue;
                        }
                        int j = f.f3arg[i];
                        chain[i] = '(';
                        chain[j] = ')';
                        f.traceV(i, j, chain);
                        sum += f.getV(i, j) + f.em.extStem(i, j);
                        i = j + 1;
                    }
                    int re = f.em.evalStructure(chain);
                    if (sum != global || re != global) {
                        ++lf;
                        printf("LOCAL chain sum=%d rescore=%d global=%d\n%s\n%s\n", sum, re,
                               global, s.c_str(), chain.c_str());
                    }
                    if (chain != gdb) {
                        ++cooptimal;
                    }
                }
            }
        }
    }
    printf("local:  %d/%d consistent (%d mismatches); %d co-optimal chain structures\n",
           lt - lf, lt, lf, cooptimal);
    return (fails || lf) ? 1 : 0;
}
