# FlowTT 리뷰 대응 — 실험계획 / 결과 / 답변 정리 (한글)

플랫폼: RTX A6000(L2 6MB, 84 SM) ×4, CUDA 12.8, PyTorch 2.8, conda `ttrec`.
latency = 임베딩 전용 마이크로벤치(`tt_emb_perf.py`, CUDA event), 정확도 = 자체 단일-GPU DLRM
(`rebuttal_accuracy.py`, dense=`pytorch` / TT=`flowtt`,`ecorec`,`elrec`).

---

## Review A

### A.1 3코어·rank32·dim32 고정 설정을 벗어나도 동작하나?
- **계획:** Meta-240/788에서 dim∈{16,32,64}×rank∈{8,16,32,64} 스윕(추론+학습), 4개 기법 비교.
- **결과(Meta-240 추론, FlowTT/최강baseline):** d16r32 1.06× / d32r8 1.16× / d32r16 1.25× /
  d32r32 1.37× / d64r32 1.56× (학습은 1.6–2.5×). Meta-788(d32r32): 추론 1.29×, 학습 1.80×
  (FBTT 대비 2.7×/7.5×). **단 d32r64는 FlowTT 커널이 공유메모리 한계로 실행 실패**(baseline은 동작).
- **답변:** FlowTT의 이점은 고정 설정을 넘어 일반화되며 dim·rank가 커질수록 재사용 연산이 늘어
  **이점이 더 커진다**. 3코어는 TT-Rec/EcoRec/EL-Rec/FBTT 공통 표준이라 공정 비교를 위해 동일하게 사용했고,
  prefix 재사용 원리는 코어 수가 늘수록(=prefix가 길어질수록) 더 유리해진다(현재 커널은 3코어 특화 →
  임의 코어 일반화는 구현 과제, 향후 과제로 명시).

### A.2 prefix sharing 양에 얼마나 민감한가?
- **계획:** (a) Meta/실데이터의 prefix 공유 통계 직접 계산, (b) zipf skew(1.1→3.0)로 공유량을 제어해 latency 측정.
- **결과:** Meta 재사용(=dedup+prefix grouping으로 줄어드는 stage-1 연산) 비율 0.58/0.71/0.74(240/480/788)
  → **규모가 클수록 공유 증가**. zipf는 skew↑일수록 평균 prefix 그룹 3.2→8.9, FlowTT 추론 13.1→11.0ms로 개선.
- **답변:** 이점은 "절대 재사용 연산량 ≈ (코어 GEMM 크기)×(공유율)×(batch)×(feature 수)"에 비례.
  공유가 많을수록·규모가 클수록 이득이 커지며, Meta 대형 벤치에서 그 효과가 극대화된다.

---

## Review B

### B.1 end-to-end DLRM / 시스템 수준 speedup
- **계획:** 실제 `dlrm_pytorch.py`로 실제 multi-hot meta 로더 기반 full-DLRM end-to-end 측정(NVTX).
- **결과:** 임베딩이 forward의 **99.7%**. 실제 multi-hot Meta-788 full-DLRM per-iter:
  **FlowTT 1106ms < EcoRec 1537(1.39×) < EL-Rec 1548(1.40×) < FBTT 1940(1.75×)** — FlowTT 최速.
- **답변:** 임베딩이 forward를 지배하므로 임베딩 가속이 시스템 가속으로 거의 1:1 전이됨이 실측됨.
  (주의: meta는 multi-hot이라 prefix 공유가 풍부 → FlowTT 강점; Criteo/avazu 같은 bag-1 소수-feature는
  입력 파이프라인 지배로 경량 커널 우세 — B.3 교차점.)

### B.2 실제 워크로드 prefix sharing 통계
- **계획:** mixed-radix 변환 후 unique율·prefix 그룹 크기 분포·재사용율 산출.
- **결과:** Meta-240/480/788: dup-reuse 0.51/0.65/0.68, 평균 그룹 1.17/1.19/1.24, 총 절감 0.58/0.71/0.74.
- **답변:** 실(대규모) 워크로드에서 58–74%의 stage-1 연산이 재사용 가능하며, 테이블 수가 많을수록 증가한다.

### B.3 낮은 sharing에서의 성능 / 오버헤드가 이득을 넘어서는 지점
- **계획:** zipf 저skew + 소형 실데이터(avazu card 중앙값 3, aliccp 403)에서 측정.
- **결과:** 소형 테이블·소수 feature에선 절대 재사용량이 작아 **FlowTT 추론이 오버헤드 지배**가 되어
  경량 커널(FBTT)이 우세(FlowTT 0.4–0.5×). 단 학습은 여전히 우세(1.1–1.7×)하고 EcoRec은 항상 능가.
  Criteo에선 배치↑일수록 FBTT와의 추론 격차 2.7×→1.23×로 좁혀짐(논문의 배치-스케일 경향 재현).
- **답변:** 교차점은 공유 "비율"보다 "절대 재사용 연산량"이 결정. 대형 테이블·큰 배치·많은 feature에서
  재사용이 고정 오버헤드를 압도한다(=FlowTT가 노리는 대규모 TT 영역).

---

## Review C

### C.1 실제 추천 trace + dense 대비 정확도 보존
- **계획:** (1) FlowTT forward의 수치 동등성 검증, (2) 실제 Criteo Kaggle/Terabyte에서 dense vs TT 학습 후 AUC 비교.
- **결과:**
  - 수치 동등성: forward max_abs_diff 9.2e-5(fp32 노이즈) → 추론은 표준 TT와 동일.
  - Criteo Kaggle(2M, card≤10M): dense 0.7687 / FlowTT 0.7496 / EcoRec 0.7501, mem 13.3× 절감.
  - Criteo **Terabyte 전체 day_0(195.8M, card≤20.6M)**: dense **0.7913** / FlowTT **0.7379** / EcoRec 0.7375,
    mem **≈108× 절감**(161MB vs 17.3GB).
- **답변:** **FlowTT는 표준 TT와 정확도 동일**(모든 데이터에서 EcoRec과 ≤0.001 AUC). dense–TT 격차는
  TT-rank 압축 고유 비용으로 FlowTT와 무관하며, 적당히 학습된 데이터(0.019)에선 작지만 **테이블이 완전히
  학습되면 0.053까지 커진다**(rank-32 용량이 병목; rank↑로 완화). 그 대가로 ~100× 메모리를 절감한다.

### C(기타) 단일 플랫폼 / L2 캐시 아키텍처 민감도
- **계획:** A6000 1종뿐이라 `cudaLimitPersistingL2CacheSize`(persisting L2 예산)를 sweep해 L2 용량 민감도를 프록시 측정.
- **결과:** L2 활성화 시 추론 ~3–4%, **학습 ~12% 개선**(Meta-240 870→766ms). 4.5MB(0.75)는 A6000이 거부
  → 이점은 물리 L2(6MB)에 상한.
- **답변:** FlowTT의 L2 checkpoint 재사용은 L2 용량에 민감하며, L2가 큰 GPU(H100 50MB)는 여유가 더 크다.
  단일 플랫폼 한계는 명시하고 cross-architecture는 향후 과제.

---

# 리뷰어 입장에서 본 부족한 점 (self-critique)

## 치명적/직접적으로 반론 가능한 부분
1. **"3코어 초과"를 실제로 보여주지 못함(A.1).** 리뷰어 질문의 핵심인 4코어를 분석/논증으로 회피했고,
   오히려 rank64에서 커널이 실패(공유메모리 한계)했다. "일반화된다"는 주장과 "현재 커널은 못 한다"는
   사실이 충돌 → "그래서 되긴 되냐"는 재질문이 가능. 최소한 4코어 소규모 프로토타입 수치가 필요.
2. **실데이터에서 추론이 진다(B.3/C.1).** 모든 공개 실데이터(≤26 feature)에서 FlowTT 추론이 FBTT/EL-Rec에
   뒤진다. 논문의 추론 이득(42.2%)은 240–788 feature의 **합성** Meta에만 의존 → "현실 워크로드엔 feature가
   20–26개뿐인데 그럼 추론 이득은 실재하냐"는 반박에 취약. "Meta는 산업 규모 프록시"라는 변론은 있으나
   합성 의존이라는 약점은 남음.
3. **정확도 격차가 스케일에서 커짐(C.1).** full Terabyte에서 dense−TT가 0.053(AUC)까지 벌어졌다. "rank를
   키우면 줄고 아직 수렴 안 됨"은 **주장일 뿐 미검증**(rank 스윕·추가 epoch 안 함). 정확도를 중시하는 리뷰어에겐
   "약 0.05 AUC 손실"이 부담. CTR에서 0.001 AUC도 유의한 점을 감안하면 보강 필요.

## 방법론적 일관성/완결성 부족
4. **본 latency 결과의 FlowTT는 L2 최적화가 꺼진 빌드였다.** 메인 측정은 `actual_limit=0`(L2 비활성) .so로 했고
   L2는 Exp6에서만 켰다. 즉 논문이 핵심 기여로 든 L2 checkpoint가 메인 수치에 미반영 → 일관성 지적 가능.
   (켜면 더 좋아지므로 결과 방향은 유지되지만, 측정 구성의 명료성 부족.)
5. **B.1 end-to-end — 해결됨.** 실제 `dlrm_pytorch.py` + 실제 multi-hot meta 로더로 full-DLRM
   end-to-end를 측정해 FlowTT 최速 확인(1106ms vs EcoRec 1537/EL-Rec 1548/FBTT 1940). 단 분산
   multi-GPU AllToAll 통신은 단일노드라 미측정(향후 과제). (교훈: meta를 npz로 bag-1 평탄화하면
   multi-hot 구조가 깨져 비교가 무효 — 반드시 실제 KJT 로더 사용.)
6. **정확도 비교의 통제 부족.** dense(lr0.05)와 TT(lr0.01) LR이 다르고, dense는 ep0서 과적합·TT는 계속 상승해
   "3 epoch 시점 비교"가 공정 수렴 비교가 아님. 동일 조건 하이퍼파라미터 탐색·수렴까지 학습이 필요.
7. **B.2 통계가 단일 배치(8192) 기준.** 공유율은 배치 크기에 민감한데 분포 전체·다중 배치·배치별 변화는 미제시.
   또 "산업 워크로드"라기엔 Meta는 합성이고, 실데이터(Criteo) 통계는 측정은 했으나 답변 본문에 충분히 강조 안 됨.

## 범위/하드웨어 한계
8. **하드웨어 민감도는 프록시일 뿐(C).** 리뷰어는 GPU 아키텍처 민감도를 물었는데 A6000 1종 + L2-frac 프록시로
   대체했다. 게다가 추론 L2 이득은 3–4%로 작고 노이즈가 있으며 0.75는 실패 → 근거가 약함. 실제 2종 이상 GPU 필요.
9. **Terabyte는 day_0 1/24만, multi-GPU·multi-day·전체 4.25B는 미수행.** "메모리/latency는 cardinality로 결정"이라
   변론했지만, 전체 규모 수렴 정확도/분산 학습은 여전히 공백.
10. **rank64 실패는 미해결 음성결과.** 온칩 fusion의 rank 상한을 솔직히 드러냄 → FlowTT 적용 가능 범위 제약.

## 보강 우선순위 제안(리뷰어가 납득할 최소선)
- (高) 4코어 소규모 실증 1점 + 정확도 rank 스윕(rank 16/32/64로 dense 격차가 줄어듦을 실측).
- (高) FlowTT L2-on 빌드로 메인 latency 재측정(일관성 확보) + 진짜 end-to-end(데이터로더 포함) 1구성.
- (中) Criteo 등 실데이터 prefix-sharing 통계를 답변 본문에 명시, 배치별 공유율 곡선 추가.
- (中) 정확도 비교 동일 하이퍼파라미터·수렴까지 학습으로 재실행.
- (가능 시) 2번째 GPU 아키텍처(예: A100/H100/소비자급) 1종에서 핵심 표 재현.
