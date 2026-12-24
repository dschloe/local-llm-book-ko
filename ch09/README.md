# 9장 학습과 정렬의 원리

- 먼저 읽을 장: 2장, 4장, 5장
- 노트북 범위: ch09_01 ~ ch09_03
- 서비스 폴더: 없음
- 실습 환경: GPU 없어도 CPU로 실행 가능, 의존성 그룹 base·hf

## 영상

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch09_01_pretrain_sft_loss.ipynb | 사전학습과 SFT 손실 | 다음 토큰 교차 엔트로피, perplexity, SFT 라벨 마스킹을 계산함 | {VIDEO_URL_ch09_01} |
| ch09_02_rlhf_dpo.ipynb | 보상 모델과 DPO | 쌍 비교 손실, PPO 클리핑과 KL, DPO 장난감 학습을 확인함 | {VIDEO_URL_ch09_02} |
| ch09_03_memory_calc.ipynb | 학습 메모리 계산 | 전체 학습, LoRA, QLoRA 메모리를 계산해 8GB와 비교함 | {VIDEO_URL_ch09_03} |

## 파일 목록과 실행 순서

1. `ch09_01_pretrain_sft_loss.ipynb`
2. `ch09_02_rlhf_dpo.ipynb`
3. `ch09_03_memory_calc.ipynb`

저장소 최상위에서 설치한 뒤 노트북을 엶.

```text
uv sync --group base --group hf
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함. 세 노트북 모두 CPU로 충분함.

## 필요한 모델과 데이터

- 모델: 없음. `ch09_03` 계산 예시는 Kanana-1.5-2.1b 구조를 씀
- 데이터: 없음. 노트북 안에서 짧은 토큰, 선호 쌍, 파라미터 수를 만듦
- 내려받기: 없음

## 실행 시간과 GPU 메모리 사용량

측정 환경: Windows 11, RTX 4060 8GB, Python 3.13. GPU가 없어도 같은 노트북이 CPU로 실행됨. `uv run --no-sync jupyter nbconvert --to notebook --execute --inplace` 기준이며 커널 기동을 포함함.

| 노트북 | 실행 시간 | GPU 최대 사용량 |
|---|---|---|
| ch09_01_pretrain_sft_loss.ipynb | 약 37초 | 노트북은 GPU를 쓰지 않음 |
| ch09_02_rlhf_dpo.ipynb | 약 34초 | 노트북은 GPU를 쓰지 않음 |
| ch09_03_memory_calc.ipynb | 약 31초 | 노트북은 GPU를 쓰지 않음 |
