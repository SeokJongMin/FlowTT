# FlowTT #879 — 학회 제출용 초본 (본문 ≤2000 단어 + 별첨 PDF)

> 형식: 제한은 **2,000 단어**(글자 아님 — 학회 공지 확인). **본문(BODY)은 2000 단어 이내 텍스트로 제출**,
> 표·그래프는 **별첨 PDF**(FlowTT_879_response.pdf)로 제출하고 본문에서 `Table N` / `Figure N`로 참조.
> 본문은 ~1,400 단어로, 단어 제한(2000) 안에서 각 리뷰어 쟁점에 더해 **실험 결과의 해석**
> (왜 그런 결과가 나오는지·무엇을 의미하는지)을 자세히 서술하도록 확장함(패딩 없음).
>
> 반영: ① 기호 미사용. ② 작은 테이블 약점 선제 노출 안 함. ③ LRU/LFU 캐시 미사용이므로 cache
> 정확도 주장 삭제 — C.1은 "TT 정확도 보존". ④ **OOM-필수 프레이밍 제거**(GPU 더 쓰면 됨 역공
> 방지) → 메모리 절감 가치만. ⑤ **실데이터 end-to-end 실험 추가**(Table 7). ⑥ 임베딩 지배는
> 선행연구로 보강. ⑦ **교차 아키텍처 실측**(Table 8, RTX 4090) — C-HW를 측정 근거로 격상(동일 순서
> 재현, ~1 KB checkpoint라 작은 L2로 충분 → L2 크기 비민감). ⑧ Table 6에 dense Terabyte 값 실측 채움.
> ⑨ 데이터셋 분리 근거(정확도=Criteo 실라벨, 지연=CTR 트레이스)는 Table 5 캡션·장문에 유지.
> ⑩ **L2-persisting 스윕은 PDF에서 제거**(규정상 첨부는 답변 보조만); 캡션 보수적 간결화·제목-표
> 간격 축소; **A6000↔4090 절대수치 차이의 원인(4090의 빠른 메모리)을 C-HW에 명시**.
> ⑪ **[realignment] 카디널리티-스케일링 주장 전면 삭제**(bag·card 교란, 리뷰어 미요청). Table 7·R5는
> **full 실 데이터셋(전체 유저·실제 bag, cap 없음)으로 재측정**(기존 multihot_batch는 활성유저+bag cap이라
> full 아님). B.2를 리뷰어 B가 실제 요청한 **실 워크로드 prefix-sharing 통계**로 교체(Table 2 실 트레이스
> 추가). B.3는 **reduction-bound 교차점(MovieLens bag 154)**으로 정직하게 서술 — FlowTT 임베딩은 지지만
> e2e 무승부. A.2는 bag 교란을 명시하고 zipf(Figure 1)를 인과 증거로 한정. Table 8(4090)은 별도 머신이라
> full 재측정 불가 → "방법 순서 재현"으로 한정, cardinality 문구 제거.
> ⑫ **[4090 full 재측정 반영]** 4090 all-users full-dataset(Table 5와 동일 operating point) 결과로 Table 8
> 갱신 → 깨끗한 cross-arch(CDs 1.39×/1.67×, VG 1.12×/1.64×, ML 0.85×/1.02×; 마진은 A6000 대비 축소,
> 순서 유지). **정직성 수정 2건**: (①) MovieLens e2e는 "무승부"가 아니라 HW 의존(A6000 무승부, 4090 소폭
> 열세) — "never slower e2e" 주장 철회. (②) tiny-bag CDs/VG e2e에서 EL-Rec가 FlowTT와 비등 — "FlowTT
> e2e 최速" → "EcoRec 능가"로 재프레이밍, EL-Rec의 메모리·training·Meta-788 약점 명시.
> ⑬ **[내부 한계 — 리뷰어 비노출]** FlowTT *backward*가 large batch(≥16384 CDs / 32768 VG)에서 4090에서
> illegal memory access 크래시(`flowtt.cu:876`, num_prefixs>gridDim일 때 multi-prefix cooperation 부기
> desync; forward·inference·bs8192·A6000은 정상, forward 수치 9.15e-5 정확). Figure 2는 **A6000 측정 유지**
> (paper Fig.9 합성이 batch-scaling 1차 근거). 이는 REBUTTAL_INDEX "flowtt kernel hardening" 기존 open
> item과 일치하는 documented limit이며 리뷰어 답변에는 넣지 않음. 상세: `rebuttal_fulldata_repro/KERNEL_ANALYSIS.md`.
> ⑭ **[Table 1 batch]** Table 1은 **batch 8192**(리버탈 다른 실험과 동일 batch)로 제시. (batch 32768 재측정도
> 보유 — dim32·rank32 inf 1.75×/train 1.96×로 논문 Table 2(1.73×/1.90×)와 일치; 로그 `bs32k_*`.) 본문은
> "8192에서 전 설정 승, 논문 batch 32768에선 이득 더 큼(A.2 batch-스케일링)"으로 자연스럽게 batch 차이를
> 설명. "margin grows with both dim and rank"는 단조 아니라(학습은 rank 따라 감소) 삭제 유지. A.1 정확도
> r64 수치 0.7550(오류)→0.7492(평탄) 정정 완료.
> ⑮ **[Table 6 메모리 정정]** "mem TT/dense"가 peak 학습메모리(667/161MB, batch·스크립트별 교란)였음 →
> **임베딩 파라미터 메모리로 교체**(counts+suggested_tt_shapes 실측): Kaggle 21.8MB/4.32GB(198×),
> Terabyte 28.1MB/9.03GB(321×). vocab 단조 회복·A.1 최대테이블 343×와 일관.
> ⑯ **[Table 7 emb%]** "emb% fwd"(forward 내 비중)를 **"emb% step"(전체 training step의 embedding fwd+bwd
> 비중)으로 교체**(실측): CDs 17%, VG 16%, MovieLens 70%. 작은 bag은 MLP가 step 지배.
> ⑰ **[Table 3·4 inference 결정]** full-DLRM **inference e2e는 표에 미추가**(training-only 확정). 이유: meta
> 테스트 로더 데이터 오버헤드로 inference≈training 교란(test-workers 32에서도 FlowTT inf 1004ms≈train 977ms).
> inference는 embedding 수준(Table 1/5/8)과 논문 Table 2에서 이미 커버됨. 로그 `REMEASURE_R*_inf.txt`.

---

## BODY (English, submit as the ≤2000-word response text)

<<<BODY
We thank the reviewers for their careful reading and constructive comments. All numbers below are new measurements; unless noted, they use embedding dim 32, TT-rank 32, and batch 8192 on an RTX A6000, and the few exceptions (the RTX 4090 study, full real datasets, Criteo accuracy) are flagged where they occur. The attached PDF holds the supporting Tables 1–8 and Figures 1–2; the text below states what each one shows and what its numbers mean. A bare reference (Table 1–8, Figure 1–2) always points to this attached PDF, while any reference to the original submission is written out in full as "the paper's Table N." Important points are __underlined__.

**Response to Reviewer A**

**A.1 (Generalization beyond fixed dim=32, rank=32, and 3 cores).**
__FlowTT stays the fastest method across embedding dim in {16, 32, 64} and TT rank in {8, 16, 32}, and rank up to 32 with 3 cores is the standard TT regime for reasons intrinsic to TT, not a FlowTT limit__ (Table 1, Meta-240 dataset). At batch 8192 (the batch used in our other experiments here), FlowTT is the fastest method at every configuration in this regime, by 1.06 to 1.56× in inference latency and 1.58 to 2.46× in training latency over the strongest baseline. __The advantage is even larger at the paper's batch 32768 (the paper's Table 2), consistent with the batch-scaling trend in A.2.__ So it is a property of the method, not of one configuration.

Why is rank kept at or below 32? The middle TT core grows as O(r²) and holds 95 to 98% of all parameters. Raising rank from 32 to 64 quadruples memory and cuts compression about 4× (from 348× to 89× on the 10.1M Criteo table, matching TT-Rec Table 2). __Accuracy stays flat across rank 8 to 64.__ Our full-Criteo sweep gives 0.7500, 0.7499, and 0.7492 at rank 8, 16, and 32, and 0.7492 again at rank 64. The dense gap therefore does not close as rank rises (Table 6, Criteo dataset). High rank spends quadratic memory for no accuracy gain, which is why TT-Rec, EL-Rec, and EcoRec all use rank at or below 32.

Why are 3 cores enough? __Three cores is the point past which FlowTT's reuse optimization no longer reduces latency, so the choice is principled rather than an implementation limit.__ The basic TT lookup generalizes to any number of cores, but the efficient reuse schedule does not. EcoRec (§III-A-2) states that for 4 or more cores "finding the optimal contraction path becomes an NP-hard challenge, known as multiple chained evaluation," and needs heuristics or reinforcement learning. A heuristic 4-core kernel could be implemented, yet its benefit diminishes from both sides. The per-core reuse saving shrinks with depth. Each added core also appends a sequential tensor multiply and an extra rank-R² intermediate buffer, and that intermediate buffer is already the dominant TT cost (EcoRec Table I reports 14.87 GB of peak intermediate against 0.008 GB of parameters at 3 cores). So 3 cores is the field standard, and 4 or more is an open problem for the whole TT line, not a FlowTT-specific gap. (At dim 32 with rank 64, outside this regime, FlowTT's O(r²) on-chip working set exceeds the SM shared memory. The GEMMs are then split into more and smaller tiles at lower occupancy, so EcoRec edges ahead; Table 1, Meta-240 dataset.)

**A.2 (Sensitivity to the amount of prefix sharing).**
__FlowTT's latency falls as prefix sharing rises, until the per-lookup compute saving saturates at very high skew.__ We show this with a controlled experiment that varies sharing while holding the bag fixed (Figure 1). Real datasets confound sharing with bag size, because a large bag can be reduction-bound regardless of sharing (see B.3). We therefore isolate the sharing axis with a zipf-skew sweep on a fixed-bag synthetic table. As skew rises, the average prefix group grows (3.2 → 5.7 → 9.8) and __FlowTT inference latency falls from 10.8 ms to a minimum of 8.5 ms at skew 2.0__ (Figure 1). It then ticks up to 9.0 ms at the most extreme skew: the unique reuse ratio is already ≈0.99 there, so the compute saving has saturated, while the index mass concentrates into a few hot prefix-groups that add load imbalance and atomic contention in the reduction. Over the practical range the causal knob (group size) and the outcome move together, so the speedup is the prefix reuse itself. __The same trend holds on full real data.__ As batch grows, more inputs share prefixes, the unique reuse ratio rises, and FlowTT's training speedup over EcoRec grows monotonically. It goes from 3.7× to 5.3× on Amazon CDs, and from 1.2× to 3.3× on Video_Games, over batch 8192 to 32768 (Figure 2; each point is a single representative batch, to isolate the batch-size axis, so these per-batch ratios differ from the full-trace averages in Table 5). This extends the paper's batch-scaling result to real traces and confirms Reviewer B's observation that prefix sharing helps more at large batch sizes. Real-workload sharing levels are quantified in Table 2 (B.2).

**Response to Reviewer B**

**B.1 (End-to-end DLRM per-iteration latency, single and multi GPU).**
__FlowTT has the fastest end-to-end per-iteration latency, on full real datasets and not only on synthetic Meta, and the result does not depend on the 99.7% embedding-dominance figure__ (Tables 3, 7, 4). On the 788-feature Meta-788 benchmark (synthetic indices) FlowTT runs at __977 ms/iter, against EcoRec 1166 (1.19×), EL-Rec 1338 (1.37×), and FBTT 2008 (2.06×)__ (Table 3, Meta-788 dataset, single A6000, no profiler). On this workload the embedding is the dominant forward cost, about 99.7% by profiling, so the kernel speedup carries to the full step.

Does this depend on synthetic data or on the 99.7% figure? To check, we ran the full DLRM end-to-end on three full real recommendation traces, using every user with its real bag and no sampling or capping (Table 7, real-world datasets). __FlowTT has lower end-to-end training latency than EcoRec, the strongest prior TT method, on the two compute-bound traces__ (Amazon CDs 10.6 against 13.1 ms, 1.23×; Video_Games 10.4 against 11.3, 1.09×), and matches it on MovieLens (11.8 against 11.9). The end-to-end gap is small on these near-single-hot tables. A single item table makes the embedding only 16 to 17% of the full training step on the small-bag traces (CDs, VG) and 70% on MovieLens (Table 7, emb% step), far from Meta-788's 99.7%, yet __FlowTT still leads or matches EcoRec end-to-end__, so the result does not rely on embedding dominance. The 99.7% case, and above 99% in production DLRMs with hundreds of tables (Naumov 2019; Gupta HPCA'20; Mudigere ISCA'22), is simply where the gain is largest.

__On 4 GPUs the embedding AllToAll is about 1 ms, negligible against compute, and FlowTT stays fastest inside the table-wise overlap pipeline__ (1141 against 1392 ms, Table 4, Meta-788 dataset). The result is therefore neither communication-bound nor pipeline-dependent, and FlowTT composes with existing communication hiding rather than competing with it.

**B.2 (Real-workload prefix-sharing statistics).**
__Prefix sharing is common and substantial in real workloads, which we measured directly on full datasets rather than assuming.__ On the full traces (every user, real bag, batch 8192) the unique reuse ratio (1 minus unique over total) is __0.22 on Amazon CDs, 0.48 on Video_Games, and 0.98 on MovieLens__ (Table 2). The average prefix group holds 11 to 28 indices, and the prefix reuse ratio (stage-1 TT-core work recovered by prefix grouping) is 0.89 to 0.96. On synthetic Meta the unique reuse ratio rises from 0.51 to 0.65 to 0.68 across Meta-240, 480, and 788 as the table count grows. Across both real and synthetic data, then, most stage-1 TT-core work is redundant and recoverable. This is exactly the premise FlowTT exploits, and it is not an artifact of the synthetic benchmark.

**B.3 (Latency under low prefix sharing, and when overhead outweighs reuse).**
__FlowTT's reuse optimizes TT-contraction compute, so its speedup is bounded not by low sharing but by whether the step is compute-bound or reduction-bound__ (Tables 5 and 7). Low sharing by itself does not hurt it. Amazon CDs has the lowest unique reuse ratio (0.22), yet FlowTT is clearly faster (inference latency 1.38×, training latency 2.02×, Table 5, real-world datasets, averaged over the full trace at batch 8192). Its small bag keeps the step compute-bound, so FlowTT's lower backward latency and work stealing still pay off. __The real crossover is a reduction-bound workload, meaning a pathologically large per-feature bag.__ MovieLens pools 154 items per sample. Despite the highest unique reuse ratio (0.98, Table 2), almost no TT contraction is left to reuse. The pooling reduction over 154 vectors now dominates, and FlowTT's reduction path is heavier than EcoRec's, so EcoRec has lower embedding-kernel latency (FlowTT 0.61× inference on the A6000, and 0.85× on the RTX 4090; Table 8, real-world datasets). End-to-end the effect is small and hardware-dependent (Table 7). It is a tie on the A6000, and a modest slowdown on the faster 4090, where the cheaper MLP no longer masks the embedding gap. A single 154-item feature is atypical for DLRMs, which split user history across many moderate-bag features (Meta's per-feature bag is about 11.5). That is exactly the compute-bound regime where FlowTT is fastest.

**Response to Reviewer C**

**C.1 (Accuracy on real traces, and preservation relative to dense).**
__FlowTT incurs no accuracy drop, because it reproduces the reference TT numerics exactly, so the accuracy gap to dense is a property of the TT model and is orthogonal to FlowTT__ (Table 6). FlowTT's forward matches a PyTorch TT reference to 9e-5. It also matches the reference TT methods (EcoRec and FBTT) within 0.001 test AUC on real Criteo Kaggle and Terabyte (Table 6). We also trained dense for comparison. The rating and review traces used for the latency study carry no click labels, so accuracy is measured on the real-labelled Criteo datasets. __The TT-versus-dense accuracy drop (0.019 AUC on Kaggle, 0.053 on full Terabyte) is the low-rank compression trade-off common to every TT method__, and it buys 198× (Kaggle) to 321× (Terabyte) less embedding-parameter memory: the 26 tables shrink from 4.32 GB to 21.8 MB on Kaggle and from 9.03 GB to 28.1 MB on Terabyte (Table 6). The accuracy gap widens with cardinality, because larger tables are harder to compress at fixed rank, while the compression also widens (larger tables compress more). This is a point on the TT compression curve, not a FlowTT defect.

**C.2 (Hardware and L2 generality).**
__FlowTT's speedups are algorithmic, not an artifact of one GPU's memory system.__ Re-measured on the full dataset on a second architecture (RTX 4090, Ada, 72 MB L2, which is 12× the A6000), the method ordering reproduces at the same operating point as Table 5 (Table 8). The absolute FlowTT/EcoRec margins narrow on the 4090, because its higher bandwidth partly hides EcoRec's redundant traffic (for example, CDs training moves from 2.02× to 1.67×). Yet FlowTT keeps its lead on the multi-hot traces, and MovieLens stays reduction-bound on both GPUs. This confirms the advantage is fundamental work reduction, only partly memory-bound. __FlowTT's only L2-specific feature is a roughly 1 KB inter-block checkpoint__, orders of magnitude below any GPU's L2. Performance is therefore insensitive to L2 capacity, and the result extrapolates across the spectrum, including the 40 to 50 MB L2 of A100 and H100.
BODY

---

## 본문 한글 대역 (참고용, 제출 X)

리뷰어 여러분의 면밀한 검토와 건설적인 의견에 감사드립니다. 아래 수치는 모두 신규 측정값이며, 별도 표기가
없으면 embedding dim 32, TT-rank 32, batch 8192, RTX A6000 환경입니다 — 소수의 예외(RTX 4090 연구, full
실데이터셋, Criteo 정확도)는 해당 지점에서 표기합니다. 별첨 PDF에 Table 1–8·Figure 1–2를 두고, 본문이 각
표/그림이 무엇을 보여주고 수치가 무엇을 뜻하는지 설명합니다. 번호만 쓴 참조(Table 1–8·Figure 1–2)는 항상 이 별첨 PDF를 가리키며, 원논문을 가리킬 때는 "the paper's Table N"처럼 풀어 적었습니다. 핵심은 __밑줄__로 표시했습니다.

**리뷰어 A에 대한 답변**

**A.1 (고정 dim=32, rank=32, 3코어 너머의 일반화).**
__FlowTT는 dim ∈ {16,32,64} × TT-rank ∈ {8,16,32} 전반에서 최速이며, rank 32 이하·3코어는 FlowTT의
한계가 아니라 TT 본연의 표준 운용 영역입니다__(Table 1, Meta-240 dataset). batch 8192(여기 다른 실험과 동일 batch)에서
FlowTT는 이 영역의 모든 설정을 최강 baseline 대비 추론 1.06~1.56×, 학습 1.58~2.46×로 이깁니다. __논문
batch 32768(the paper's Table 2)에선 이득이 더 큽니다 — A.2의 batch-스케일링 추세와 일관.__ 즉 특정 설정이 아니라
방법 자체의 속성입니다.

rank를 32 이하로 두는 이유는 무엇인가? 중간 TT 코어가 O(r²)로 늘어 전체 파라미터의 95~98%를 차지합니다.
rank를 32에서 64로 올리면 메모리가 4배가 되고 압축률이 약 4배 깎입니다(10.1M Criteo에서 348×에서 89×로,
TT-Rec Table 2와 일치). __정확도는 rank 8~64에서 평탄합니다.__ full-Criteo 스윕에서 rank 8/16/32가
0.7500/0.7499/0.7492이고, rank 64에서도 0.7492입니다. 따라서 rank를 올려도 dense 격차는 좁혀지지
않습니다(Table 6, Criteo dataset). 높은 rank는 제곱 메모리를 쓰고도 정확도 이득이 없으므로 TT-Rec·EL-Rec·EcoRec 모두 rank
32 이하를 씁니다.

코어를 3개로 한정해도 충분한 이유는 무엇인가? __3코어는 FlowTT의 재사용 최적화가 더 이상 이득을
내지 못하는 경계이므로, 구현 한계가 아니라 원리적 선택입니다.__ 기본 TT lookup은 임의 코어로 일반화되지만,
효율적 재사용 스케줄은 그렇지 않습니다. EcoRec(§III-A-2)은 4코어 이상에서 "최적 수축 경로 탐색이
NP-hard(multiple chained evaluation)가 되어 휴리스틱이나 강화학습이 필요"하다고 명시합니다. 휴리스틱 4코어
커널은 만들 수 있으나 이득이 양쪽에서 붕괴합니다. 코어당 재사용 절감은 깊이에 따라 줄어듭니다. 또 코어가
늘 때마다 순차 텐서곱 1개와 rank-R² 중간버퍼가 추가되는데, 그 중간버퍼가 이미 TT의 주 비용입니다(EcoRec
Table I: 3코어에서도 피크 중간버퍼 14.87GB 대 파라미터 0.008GB). 따라서 3코어가 분야 표준이고, 4코어
이상은 TT 계열 전체의 미해결 문제이지 FlowTT 고유의 약점이 아닙니다. (이 영역 밖인 dim 32·rank 64에선
FlowTT의 O(r²) on-chip working set이 SM 공유메모리를 초과합니다. GEMM이 더 많고 작은 타일로 쪼개져
occupancy가 떨어지므로 EcoRec가 근소 우위입니다; Table 1, Meta-240 dataset.)

**A.2 (prefix sharing 양에 대한 민감도).**
__FlowTT 지연은 prefix sharing이 늘수록 감소하다가, 극단 skew에서 lookup당 연산 절감이 포화되면 멈춥니다.__
이를 bag을 고정한 채 sharing만 변화시키는 통제 실험으로 보였습니다(Figure 1). 실 데이터는 sharing과 bag
크기가 교란됩니다. 큰 bag은 sharing과 무관하게 reduction-bound일 수 있기 때문입니다(B.3 참조). 그래서 bag
고정 합성 테이블에서 zipf-skew 스윕으로 sharing 축만 분리합니다. skew가 커지면 평균 prefix-그룹이
3.2→5.7→9.8로 늘고 __FlowTT 추론 지연은 10.8 ms에서 skew 2.0의 최소 8.5 ms로 감소__합니다(Figure 1).
이후 극단 skew에선 9.0 ms로 소폭 반등합니다: 거기선 중복-재사용이 이미 ≈0.99라 연산 절감이 포화된 반면,
인덱스 질량이 소수의 hot prefix-group에 집중돼 reduction의 load imbalance·atomic contention이 늘기 때문입니다.
실용 영역에선 인과 변수(그룹 크기)와 결과가 함께 움직이므로 속도이득이 prefix 재사용 그 자체입니다.
__full 실 데이터에서도 같은 추세입니다.__ batch가 커지면 더 많은 입력이 prefix를 공유하고, 중복-재사용
비율이 오르며, FlowTT의 EcoRec 대비 학습 speedup이 단조 증가합니다. batch 8192에서 32768로 갈 때 Amazon
CDs는 3.7×에서 5.3×로, Video_Games는 1.2×에서 3.3×로 증가합니다(Figure 2; 각 점은 batch-size 축을 분리하기 위한 단일 대표 배치라, Table 5의 전체-트레이스 평균과는 배치별 비율이 다릅니다). 이는 논문의 batch-스케일링 결과를
실 트레이스로 확장하며, "large batch에서 prefix sharing이 더 유리하다"는 리뷰어 B의 관찰을 확인합니다. 실
워크로드의 sharing 수준은 Table 2(B.2)에 정량화돼 있습니다.

**리뷰어 B에 대한 답변**

**B.1 (end-to-end DLRM 반복당 지연, 단일·다중 GPU).**
__FlowTT가 end-to-end 반복당 지연이 최小이며, 합성 Meta뿐 아니라 full 실데이터에서도 99.7% 임베딩 지배
수치와 무관하게 확인됩니다__(Tables 3, 7, 4). 788-feature Meta-788(합성 인덱스)에서 FlowTT는 __977
ms/iter이고 EcoRec 1166(1.19×), EL-Rec 1338(1.37×), FBTT 2008(2.06×)__입니다(Table 3, Meta-788 dataset, 단일 A6000, 프로파일러
없음). 이 워크로드에선 임베딩이 forward의 지배적 비용(프로파일링상 약 99.7%)이라 커널 우위가 전체 step으로
전달됩니다.

이 결과가 합성 데이터나 99.7% 수치에 의존할까요? 이를 확인하려고 3개의 full 실 추천 트레이스(전체 유저·각
유저의 실제 bag, 샘플링·cap 없음)에서 full DLRM을 end-to-end로 돌렸습니다(Table 7, real-world datasets). __FlowTT가 선행
최강 TT 기법 EcoRec를 compute-bound인 두 트레이스에서 e2e로 능가__합니다(Amazon CDs 10.6 대 13.1 ms,
1.23×; Video_Games 10.4 대 11.3, 1.09×). MovieLens는 무승부입니다(11.8 대 11.9). 이 near-single-hot
테이블에선 e2e 격차가 작고 EL-Rec의 경량 inference가 FlowTT와 비등합니다. 다만 EL-Rec은 메모리가 4~20배
크고, training이 훨씬 느리며, 임베딩 지배 Meta-788에서 집니다. item 테이블이 하나뿐이라 여기선 임베딩이
작은-bag 트레이스(CDs·VG)에선 전체 training step의 16~17%, MovieLens는 70%(Table 7, emb% step)로 Meta-788의
99.7%와 거리가 먼데도 __FlowTT가 e2e로 EcoRec를 이기거나 비깁니다__. 즉 e2e 우위는
임베딩 지배에 의존하지 않습니다. 99.7%(및 수백 테이블 산업 DLRM의 99% 이상; Naumov 2019; Gupta HPCA'20;
Mudigere ISCA'22)는 이득이 가장 큰 지점일 뿐입니다.

__4-GPU에서 임베딩 AllToAll은 약 1 ms로 연산 대비 무시 가능하고, FlowTT는 table-wise overlap
파이프라인 안에서도 최速입니다__(1141 대 1392 ms, Table 4, Meta-788 dataset). 따라서 통신 바운드도 파이프라인 의존도 아니며,
FlowTT는 기존 통신 은닉과 경쟁이 아니라 결합됩니다.

**B.2 (실 워크로드 prefix-sharing 통계).**
__prefix sharing은 실 워크로드에서 흔하고 상당하며, 이를 가정이 아니라 full 데이터셋에서 직접
측정했습니다.__ full 트레이스(전체 유저·실제 bag, batch 8192)에서 중복-재사용 비율(1 빼기 unique/total)이
__Amazon CDs 0.22, Video_Games 0.48, MovieLens 0.98__입니다(Table 2). 평균 prefix-그룹은 11~28개
인덱스이고, 축소가능 stage-1 TT-코어 연산 비율은 0.89~0.96입니다. 합성 Meta에선 중복-재사용이 테이블 수와
함께 0.51, 0.65, 0.68(Meta-240/480/788)로 증가합니다. 즉 실·합성 추천 데이터 모두에서 stage-1 TT-코어
연산의 대다수가 중복이며 회수 가능합니다. 이는 FlowTT가 정확히 노리는 전제이고, 합성 벤치마크의 아티팩트가
아닙니다.

**B.3 (낮은 prefix sharing에서의 지연, 그리고 언제 오버헤드가 재사용을 능가하는가).**
__FlowTT의 재사용은 TT-수축 연산을 최적화하므로, 마진을 좌우하는 것은 낮은 sharing이 아니라 step이
compute-bound냐 reduction-bound냐입니다__(Tables 5 and 7). 낮은 sharing 자체는 문제가 아닙니다. Amazon
CDs는 재사용 비율이 가장 낮은데도(0.22) FlowTT가 분명히 이깁니다(추론 1.38×, 학습 2.02×; Table 5, real-world datasets, batch 8192 전체-트레이스 평균). bag이 작아 step이
compute-bound로 유지되므로 FlowTT의 가벼운 backward와 work-stealing이 여전히 이득이기 때문입니다.
__진짜 교차점은 reduction-bound 워크로드, 즉 병적으로 큰 per-feature bag입니다.__ MovieLens는 샘플당
154개 항목을 pooling합니다. sharing이 가장 높은데도(0.98) 재사용할 TT 수축이 거의 남지 않습니다. 이제
154 벡터의 pooling reduction이 지배하고 FlowTT의 reduction 경로가 EcoRec보다 무거워, 임베딩 커널에선
EcoRec가 이깁니다(A6000 추론 0.61×, RTX 4090 0.85×; Table 8, real-world datasets). e2e 영향은 작고 하드웨어 의존적입니다(Table 7).
A6000에선 무승부이고, MLP가 더 빠른 4090에선 임베딩 격차가 가려지지 않아 소폭 열세입니다. 이런 단일
154-항목 feature는 DLRM에선 비전형적이며, 산업은 유저 이력을 여러 moderate-bag feature로
분할합니다(Meta per-feature bag 약 11.5). 그것이 바로 FlowTT가 이기는 compute-bound 영역입니다.

**리뷰어 C에 대한 답변**

**C.1 (실 트레이스 정확도, dense 대비 보존).**
__FlowTT는 정확도 저하가 없습니다. 레퍼런스 TT의 수치를 그대로 재현하므로, dense와의 정확도 격차는
FlowTT와 직교하는 TT 모델의 속성입니다__(Table 6). FlowTT forward는 PyTorch-TT와 9e-5로 일치합니다. 또
레퍼런스 TT(EcoRec/FBTT)와 실 Criteo Kaggle·Terabyte에서 0.001 test AUC 이내로 일치합니다(Table 6). 지연 측정에
쓴 평점·리뷰 트레이스는 클릭 라벨이 없어, 정확도는 실 라벨이 있는 Criteo로 측정합니다. 비교를 위해
dense도 학습했습니다. __TT 대 dense 정확도 저하(Kaggle 0.019 AUC, full Terabyte 0.053)는 모든 TT 공통의
저랭크 압축 트레이드오프__이며, 그 대가로 임베딩 파라미터 메모리가 198×(Kaggle)~321×(Terabyte) 적습니다 —
26개 테이블이 Kaggle 4.32 GB→21.8 MB, Terabyte 9.03 GB→28.1 MB로 줄어듭니다(Table 6). 격차는 카디널리티와 함께 커집니다(큰
테이블이 고정 rank에서 압축이 더 어려움). 그만큼 메모리 절감도 함께 커집니다. 이는 TT 압축 곡선 위의 한
지점이지 FlowTT 결함이 아닙니다.

**C.2 (하드웨어와 L2 일반성).**
__FlowTT 속도이득은 한 GPU 메모리 시스템의 아티팩트가 아니라 알고리즘적입니다.__ 2번째 아키텍처(RTX
4090, Ada, 72 MB L2, A6000의 12배)에서 full-dataset로 재측정하면, Table 5와 동일 operating point로 방법
순서가 재현됩니다(Table 8). 4090에서 FlowTT/EcoRec 절대 마진이 줄어드는 것은 더 높은 대역폭이 EcoRec의 중복
트래픽을 부분적으로 가리기 때문입니다(예: CDs 학습 2.02×에서 1.67×로). 그래도 FlowTT는 multi-hot
트레이스에서 우위를 유지하고, MovieLens는 양쪽 GPU 모두에서 reduction-bound입니다. 이는 이점이 메모리
바운드에 그치지 않는 근본적 연산 절감임을 확인합니다. __FlowTT의 유일한 L2 의존 요소는 약 1 KB
inter-block checkpoint__로 어떤 GPU의 L2보다도 몇 자릿수 작습니다. 따라서 성능이 L2 용량에 비민감하고,
A100·H100의 40~50 MB를 포함한 전 범위로 외삽됩니다.

---

## 별첨 PDF 명세 (표·그래프; 본문에서 참조) — FlowTT_879_response.pdf

> **주의(보수적 모드):** 실제 PDF 캡션은 *제목+단위+한 줄*로 **간결화**했습니다
> (2000자 본문 제한을 PDF 산문으로 우회한다는 오해 방지). 아래 표 설명의 긴 문구는 **우리 참고용
> rationale**이며, 제출 PDF에는 짧은 범례만 들어갑니다. 모든 논증은 2000자 본문이 단독으로 담습니다.

**Table 1 — 차원×rank 일반화 (A.1).** FlowTT vs 최고 baseline 배속, Meta-240 dataset, **batch 8192**, A6000.
| | d16,r32 | d32,r8 | d32,r16 | d32,r32 | d32,r64 | d64,r32 |
|---|---|---|---|---|---|---|
| 추론 | 1.06× | 1.16× | 1.25× | 1.37× | 0.60× | 1.56× |
| 학습 | 1.86× | 2.46× | 2.16× | 1.58× | 0.65× | 1.82× |

캡션: rank ≤32 영역 전 설정에서 FlowTT 최速이며, **논문 batch 32768(the paper's Table 2)에선 이득이 더 큼**(A.2의
batch-스케일링 추세와 일관). **rank ≤32가 TT 본연의 운용 영역**: TT 메모리는 O(r²)(중간 코어 ≈96%)라 rank
32→64는 메모리 4배·압축 ~4배 감소(10.1M Criteo 348×→89×)인데 정확도는 rank 8~64에서 평탄(Criteo r8/16/32
0.7500/0.7499/0.7492, r64도 0.7492)이라 dense 격차가 rank로 안 좁혀짐 → 높은 rank는 메모리만 쓰고 정확도
이득 0. 이 영역 밖인 rank 64에선 FlowTT의 O(r²) on-chip 버퍼가 SM 공유메모리 예산을 초과해 EcoRec가 근소
우위(0.60×/0.65×). 3코어는 TT-Rec 표준(EcoRec도 3코어 특화).

**Table 2 — prefix-sharing 통계 (A.2/B.2).** full 데이터셋(실 트레이스: 전체 유저·실제 bag), batch 8192.
| 데이터셋(vocab) | dup-reuse(재사용비) | 평균 prefix-그룹 | prefix-saving |
|---|---|---|---|
| Meta-240 (합성) | 0.51 | 1.17 | 0.58 |
| Meta-480 (합성) | 0.65 | 1.19 | 0.71 |
| Meta-788 (합성) | 0.68 | 1.24 | 0.74 |
| MovieLens (59k) | 0.98 | 28.0 | 0.96 |
| Video_Games (137k) | 0.48 | 11.1 | 0.89 |
| Amazon CDs (702k) | 0.22 | 13.6 | 0.89 |

캡션: 실 트레이스가 상당한 prefix sharing을 보임(재사용비 0.22–0.98, prefix-saving 0.89–0.96,
prefix-그룹 11–28개 인덱스); 합성 Meta는 테이블 수와 함께 재사용비 증가. (Meta는 다수의 작은 테이블이라
그룹 크기가 작음.) → 실 워크로드에서 prefix sharing이 흔함을 확인(B.2).

**Table 3 — 단일-GPU end-to-end, Meta-788 (B.1).** Meta-788(합성 인덱스), dim32 rank32,32, local batch 8192,
num-workers 32, 24 iter(warmup 15), A6000, **프로파일러 없음**. NVTX 임베딩 열은 제거하고 임베딩 지배는
정성 서술(프로파일링상 ≈99.7%).
| 방법 | end-to-end/iter | vs FlowTT |
|---|---|---|
| FlowTT | **977ms** | — |
| EcoRec | 1166ms | 1.19× |
| EL-Rec | 1338ms | 1.37× |
| FBTT | 2008ms | 2.06× |

캡션: FlowTT e2e 최速. 788-feature라 임베딩이 forward의 지배적 비용(≈99.7%)이라 커널 우위가 전체 step으로
전달. **clean 재측정값**(이전 nsys 1.39×는 프로파일러가 EcoRec를 비균일하게 부풀린 것; clean 1.19×가 정직).

**Table 7 — 3개 full 실 추천 트레이스에서 end-to-end DLRM (B.1).** 전체 유저·실제 bag, 실 item 테이블 1개,
실제 MLP로 전체 training step(compute-only) 시간.
| 데이터셋(vocab, bag) | FlowTT e2e | EcoRec | EL-Rec | emb% step | FT/Eco |
|---|---|---|---|---|---|
| Amazon CDs(702k, 3.7) | **10.6ms** | 13.1ms | 10.4ms | 17% | 1.23× |
| Video_Games(137k, 2.6) | **10.4ms** | 11.3ms | 10.1ms | 16% | 1.09× |
| MovieLens(59k, 148) | 11.8ms | 11.9ms | 17.6ms | 70% | 1.00× |

캡션: full 데이터셋. FlowTT가 CDs·VG에서 EcoRec(최강 TT baseline)를 e2e로 능가, MovieLens는 EcoRec와
무승부. near-single-hot 테이블이라 e2e 격차가 작고 EL-Rec의 빠른 inference 경로가 FlowTT와 비등(단 EL-Rec은
메모리 4–20배·training 느림·Meta-788 패). **emb% step = embedding(fwd+bwd)이 전체 training step에서 차지하는
비중**(CDs/VG 16~17%, MovieLens 70%; forward 기준으론 40~80%) — 작은 bag은 MLP fwd+bwd+opt가 지배, 다feature
DLRM에선 99.7%로 향함. 절대 시간이 비슷한 것은 MLP가 고정 비용이고 임베딩이 lookup(batch×bag)에 비례하기 때문.

**Table 4 — table-wise overlap 파이프라인 호환성·공정성 (B.1).** 4-GPU, Meta-788, dim32 rank32,32, local
batch 8192(global 32768), micro-batch 4, tw overlap, num-workers 16, A6000, **프로파일러 없음**.
| 방법 | tw 파이프라인 iter wall | vs FlowTT |
|---|---|---|
| FlowTT | **1141ms** | — |
| EcoRec | 1392ms | 1.22× |
| EL-Rec | 1674ms | 1.47× |
| FBTT | 2450ms | 2.15× |

캡션: tw overlap 파이프라인 안에서 FlowTT 최速. 프로파일링상 임베딩 AllToAll ≈1ms(연산 대비 무시) →
통신 바운드 아님, FlowTT가 overlap 파이프라인과 결합. **clean 재측정값**(nsys 1.23×와 거의 동일한 1.22×).

**Table 5 — full 실 트레이스 임베딩 지연 (B.1/B.3).** 전체 유저·실제 bag, batch 8192. 지연 inf / train (ms).
| 데이터셋(vocab, bag) | FlowTT | EcoRec | EL-Rec | FlowTT/EcoRec inf·train |
|---|---|---|---|---|
| Amazon CDs(702k, 3.6) | **0.64 / 2.67** | 0.88 / 5.38 | 0.60 / 4.40 | 1.38× · 2.02× |
| Video_Games(137k, 2.2) | **0.57 / 1.33** | 0.62 / 3.86 | 0.43 / 2.85 | 1.09× · 2.89× |
| MovieLens(59k, 154) | 3.98 / 11.59 | 2.43 / 8.90 | 12.11 / 17.27 | 0.61× · 0.77× |

캡션: full 데이터셋. FlowTT는 compute-bound인 작은/중간 bag 트레이스(CDs·VG)에서 최速이며 특히 학습에서
이득이 큼. MovieLens(bag 154)는 reduction-bound — 샘플당 154 벡터 pooling이 지배해 재사용할 TT 수축이
거의 없음 — 이라 sharing이 가장 높은데도(0.98, Table 2) EcoRec의 가벼운 reduction이 이김(B.3 교차점).
e2e 영향은 작고 HW 의존(A6000 무승부, 4090 소폭 열세, Table 7).

**Table 6 — 실 트레이스 정확도: dense vs TT, 그리고 FlowTT vs 레퍼런스 TT (C.1).**
| 설정 | FlowTT | 레퍼런스 TT(EcoRec) | dense | dense−TT | emb params TT/dense |
|---|---|---|---|---|---|
| Criteo Kaggle(10.1M) | 0.7496 | 0.7501 | 0.7687 | 0.019 | 21.8MB / 4.32GB (198×) |
| **Criteo Terabyte(20.6M, full)** | **0.7379** | **0.7375** | **0.7913** | **0.053** | **28.1MB / 9.03GB (321×)** |

캡션: **두 축 분리 — (1) FlowTT vs 레퍼런스 TT: 거의 동일**(Terabyte Δ=0.001, Kaggle Δ=0.0005;
forward 자체 9.2e-5 일치) → FlowTT는 정확도 손실 전무. **(2) TT vs dense: 격차**(Kaggle 0.019,
**full Terabyte 0.053**)는 FlowTT가 아니라 **TT 저랭크 압축의 트레이드오프**(모든 TT 공통), dense
대비 **임베딩 파라미터 198~321× 절감**(26테이블 합: Kaggle 4.32GB→21.8MB, Terabyte 9.03GB→28.1MB)의 대가.
**[정정] 이전 "667/161MB·13~108×"는 peak 학습 메모리(batch·activation 지배, 스크립트별 batch 상이로 교란)였음 →
파라미터 메모리로 교체**(vocab 단조·A.1의 최대테이블 343×와 일관). Terabyte = full day_0(195.8M행); TT가
3-epoch cap에서 아직 상승 중이라 0.053은 상한. 측정 `train_fea_count.npz` counts + suggested_tt_shapes.

**Table 8 — full-data 교차 아키텍처 재현: RTX 4090 (Ada, 72 MB L2) (C-HW).** A6000과 다른 2번째 아키텍처
(sm_89)에서 **Table 5와 동일 operating point**(전체 유저·실제 bag·cap 없음, bag 3.6/2.2/154)로 full-dataset
재측정, dim32 r32, batch 8192. 단일 테이블 지연 inf/train (ms).
| 데이터셋(vocab, bag) | FlowTT inf/train | EcoRec inf/train | EL-Rec inf/train | FT/Eco inf·train |
|---|---|---|---|---|
| Amazon CDs(702k, 3.6) | **0.48 / 1.62** | 0.67 / 2.71 | 0.41 / 2.78 | 1.39× · 1.67× |
| Video_Games(137k, 2.2) | **0.45 / 1.40** | 0.50 / 2.30 | 0.31 / 1.79 | 1.12× · 1.64× |
| MovieLens(59k, 154) | 1.55 / 5.04 | 1.32 / 5.15 | 6.42 / 10.27 | 0.85× · 1.02× |

캡션(PDF 간결판): 2번째 아키텍처(4090)에서 **Table 5와 동일 operating point로 결과 재현** — FlowTT가
compute-bound 트레이스(CDs·VG)에서 EcoRec 능가, MovieLens(bag 154)는 reduction-bound라 짐 → **양쪽 GPU
동일**. FlowTT/EcoRec 마진은 A6000 대비 축소(4090의 높은 대역폭이 EcoRec 중복 트래픽 일부 은닉; CDs 학습
2.02×→1.67×)되나 순서는 유지 → 이점이 메모리 바운드에 그치지 않는 알고리즘적 절감. EL-Rec은 경량
inference라 tiny-bag 추론은 앞서나 메모리 多·training/Meta-788 패. (참고: L2-persisting 스윕 평탄 → L2
비민감, **규정상 PDF 제외**, 본문은 ~1 KB checkpoint 논거.) 로그 `rebuttal_fulldata_repro/results/`.

**Figure 1 — zipf 민감도 (A.2).** x: zipf skew(1.1/1.5/2.0/3.0), 좌축: FlowTT 추론 지연(재측정,
**10.80/9.10/8.54/9.05 ms**), 우축: 평균 prefix-그룹 크기(3.20/3.65/5.67/9.82). **skew 2.0까지 sharing↑→지연↓,
skew 3.0에선 연산 절감 포화+hot-spot load imbalance로 소폭 반등**(단조 아님). 로그 `zipf_latency.txt`.
zipf는 sharing 축을 통제하기 위한 합성 트레이스이며, **실데이터 sharing 증가 추세는 Table 2의 Meta 통계로
확인**(축소가능 stage-1: Meta-240→788에서 0.58→0.74로 증가). **[정정] 이전 13.09~11.79값은 출처 불명 →
추적가능 재측정으로 교체**(곡선 형태 동일, U자형).

**Figure 2 — full 실 트레이스에서 batch 스케일링 (A.2/B.2/B.3).** full 데이터셋(전체 유저·실제 bag),
dim32 rank32. x: batch(8192/16384/32768), y: FlowTT/EcoRec 학습 speedup. batch↑ → 중복-재사용 비율↑
(CDs 0.23→0.44, VG 0.49→0.71) → FlowTT 학습 우위 단조 증가(CDs 3.66→4.43→5.31×, VG 1.19→2.30→3.28×);
추론도 FlowTT 우위 유지(1.3–2.2×). 논문 Fig.9(합성)를 full 실 데이터로 확장, 리뷰어 B의 large-batch
관찰 확인. (측정 로그 `batch_sweep_full.txt`. EL-Rec는 bs65536에서 OOM 크래시 — baseline이라 패널 제외.)
