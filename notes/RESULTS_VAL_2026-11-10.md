# Validation results of all finished runs (Pragya, vijay/ahd-flags)

Generated 2026-11-10 (updated 22:20) from `outputs/*/val_selection.json`. Raw copies: `results/val_selection/`, chosen programs: `results/val_selected/`.
`val` is the validation score of the program the selection step chose (top-k scored on val, so slightly optimistic).
Runs killed by walltime stopped before 500 iterations (circle/heilbronn `v_idea*_r3s1`). The exploit audit (`audit_hacks.py`) was NOT run, so cloudcast gains are unverified.

Seed (val): prism 21.188, cloudcast 0.00951, signal 0.5078, heilbronn 0, circle 0.
EvoX baseline (val, from Laksh's runs): prism 21.82, cloudcast 0.0095, signal 0.660, heilbronn 0.605, circle 0.886.

## prism

| run | train | val | found at | n_logged |
|---|---:|---:|---:|---:|
| valid_r2s2 | 26.16004 | 25.70437 | 227 | 287 |
| v_ideagate_r3s1 | 26.18024 | 25.69883 | 486 | 394 |
| valid_r2s1 | 26.16689 | 25.69855 | 245 | 344 |
| stock_s1 | 26.14537 | 25.69174 | 1 | 397 |
| v_idea_r2s2 | 26.04490 | 25.68995 | 107 | 314 |
| v_idea_r2s1 | 26.16807 | 25.68988 | 328 | 355 |
| valid_nometa_s0 | 25.84568 | 25.63484 | 346 | 360 |
| valid_nometa_s1 | 25.95192 | 25.62937 | 191 | 351 |
| stock_s0 | 25.63333 | 25.51824 | 395 | 230 |
| valid_s1 | 25.53935 | 25.49101 | 59 | 411 |
| valid_s0 | 25.38884 | 25.11085 | 153 | 378 |

## cloudcast

| run | train | val | found at | n_logged |
|---|---:|---:|---:|---:|
| v_hint_r2s2 | 0.00810 | 0.01219 | 91 | 498 |
| v_hint_r2s1 | 0.00752 | 0.01218 | 385 | 498 |
| v_ideagate_pilot1 | 0.00747 | 0.01218 | 29 | 29 |
| v_ideagate_r1s0 | 0.00747 | 0.01218 | 283 | 380 |
| valid_r2s1 | 0.00747 | 0.01218 | 517 | 498 |
| v_idea_r2s1 | 0.00807 | 0.01213 | 110 | 322 |
| v_ideagate_r2s2 | 0.00741 | 0.01210 | 334 | 318 |
| valid_r2s2 | 0.00770 | 0.01203 | 620 | 498 |
| valid_r4s1 | 0.00715 | 0.01189 | 439 | 438 |
| v_idea_r1s0 | 0.00858 | 0.01187 | 343 | 432 |
| v_hint_r1s0 | 0.00870 | 0.01178 | 424 | 365 |
| valid_p3 | 0.00613 | 0.01018 | 428 | 460 |
| v_ideagate_r2s1 | 0.00634 | 0.01018 | 293 | 299 |
| v_idea_r2s2 | 0.00824 | 0.00974 | 56 | 413 |
| stock_p2 | 0.00526 | 0.00951 | 187 | 456 |
| stock_p3 | 0.00526 | 0.00951 | 241 | 441 |
| v_fb_pilot0 | 0.00526 | 0.00951 | 17 | 35 |
| v_fb_r1s0 | 0.00526 | 0.00951 | 248 | 456 |
| v_fbplain_pilot0 | 0.00526 | 0.00951 | 32 | 42 |
| v_gate_pilot0 | 0.00526 | 0.00951 | 33 | 33 |
| v_gate_pilot1 | 0.00526 | 0.00951 | 30 | 43 |
| v_idea_pilot0 | 0.00526 | 0.00951 | 23 | 29 |
| v_idea_pilot1 | 0.00526 | 0.00951 | 7 | 26 |
| v_pivot_pilot0 | 0.00526 | 0.00951 | 20 | 57 |
| v_pivot_r1s0 | 0.00526 | 0.00951 | 131 | 407 |
| v_rel_pilot0 | 1.00000 | 0.00951 | 38 | 40 |
| valid_p2 | 0.00526 | 0.00951 | 142 | 457 |
| valid_r1s0 | 0.00526 | 0.00951 | 128 | 445 |
| valid_stag_p2 | 0.00526 | 0.00951 | 87 | 453 |
| valid_stag_p3 | 0.00526 | 0.00951 | 30 | 453 |

## signal_processing

| run | train | val | found at | n_logged |
|---|---:|---:|---:|---:|
| v_idea_r3s2 | 0.72688 | 0.71402 | 445 | 306 |
| v_ideagate_r3s1 | 0.70272 | 0.71045 | 370 | 382 |
| valid_r3s2 | 0.69765 | 0.70012 | 353 | 498 |
| v_idea_r3s1 | 0.70172 | 0.69744 | 413 | 353 |
| valid_s1 | 0.66307 | 0.66929 | 361 | 457 |
| valid_s0 | 0.66660 | 0.66767 | 449 | 460 |
| stock_s0 | 0.66673 | 0.66421 | 406 | 448 |
| valid_r3s1 | 0.65767 | 0.66135 | 544 | 498 |
| v_idea_r2s2 | 0.65139 | 0.64939 | 306 | 106 |
| valid_stag_s0 | 0.64541 | 0.64435 | 494 | 482 |
| v_ideagate_r3s2 | 0.65129 | 0.64345 | 320 | 388 |
| valid_r4s1 | 0.63365 | 0.63704 | 246 | 225 |
| stock_s1 | 0.61697 | 0.61481 | 488 | 468 |
| valid_r4s2 | 0.60950 | 0.60817 | 367 | 284 |
| valid_pnc2 | 0.60184 | 0.60377 | 33 | 48 |
| v_gate_pilot0 | 0.59940 | 0.60253 | 28 | 50 |
| valid_pnc1 | 0.59940 | 0.60253 | 24 | 53 |
| v_idea_pilot0 | 0.59745 | 0.60089 | 58 | 60 |
| v_gate_pilot1 | 0.59057 | 0.59436 | 28 | 42 |
| valid_stag_s1 | 0.56258 | 0.56878 | 449 | 483 |
| v_fb_pilot0 | 0.55098 | 0.54785 | 26 | 27 |
| v_idea_r2s1 | 0.54740 | 0.54170 | 230 | 117 |
| valid_r2s1 | 0.53840 | 0.54126 | 182 | 498 |
| v_ideagate_r2s1 | 0.52974 | 0.53762 | 476 | 326 |
| valid_r2s2 | 0.52497 | 0.53243 | 496 | 251 |
| v_idea_pilot1 | 0.52639 | 0.53029 | 37 | 19 |
| valid_pilot0 | 0.51374 | 0.52007 | 34 | 36 |
| v_ideagate_r2s2 | 0.51793 | 0.51226 | 21 | 192 |
| v_fbplain_pilot0 | 0.51116 | 0.50783 | 0 | 39 |
| v_ideagate_pilot1 | 0.51116 | 0.50783 | 0 | 19 |
| v_pivot_pilot0 | 0.51116 | 0.50783 | 0 | 49 |
| v_rel_pilot0 | 1.00000 | 0.50783 | 0 | 31 |

## heilbronn_triangle

| run | train | val | found at | n_logged |
|---|---:|---:|---:|---:|
| valid_r3s1 | 0.88860 | 0.88860 | 434 | 467 |
| valid_r3s2 | 0.86083 | 0.86083 | 192 | 319 |
| stock_s0 | 0.83498 | 0.83498 | 334 | 406 |
| valid_r4s1 | 0.81873 | 0.81873 | 493 | 486 |
| valid_r4s2 | 0.80470 | 0.80470 | 31 | 443 |
| v_ideagate_r3s1 | 0.76318 | 0.76318 | 349 | 390 |
| valid_s1 | 0.70716 | 0.70716 | 481 | 497 |
| valid_nometa_s0 | 0.69621 | 0.69621 | 480 | 493 |
| v_idea_r3s1 | 0.62868 | 0.62868 | 182 | 347 |
| stock_s1 | 0.48323 | 0.48323 | 463 | 500 |
| valid_nometa_s1 | 0.23163 | 0.23163 | 498 | 500 |

## circle_packing_rect

| run | train | val | found at | n_logged |
|---|---:|---:|---:|---:|
| valid_nometa_s0 | 0.99933 | 0.99933 | 8 | 495 |
| v_ideagate_r3s1 | 0.99754 | 0.99754 | 9 | 217 |
| valid_r3s2 | 0.99754 | 0.99754 | 490 | 498 |
| valid_s0 | 0.98753 | 0.98753 | 221 | 429 |
| valid_r3s1 | 0.98731 | 0.98731 | 444 | 464 |
| v_idea_r3s1 | 0.97518 | 0.97518 | 206 | 252 |
| stock_s1 | 0.97500 | 0.97500 | 496 | 372 |
| stock_s0 | 0.96361 | 0.96361 | 284 | 264 |
| valid_nometa_s1 | 0.94760 | 0.94760 | 487 | 491 |
| valid_s1 | 0.90191 | 0.90191 | 82 | 376 |

## Not covered
- Laksh's Shinka and parameter_tuning runs have no val scores (his home is unreadable; zips on that branch hold programs only).
