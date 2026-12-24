# 2장 언어모델과 토큰화

- 먼저 읽을 장: 1장
- 노트북 범위: ch02_01 ~ ch02_05
- 서비스 폴더: 없음
- 실습 환경: GPU 불필요, 의존성 그룹 `base`와 `hf`

| 노트북 파일 | 꼭지 제목 | 학습 목표 | 영상 URL |
|---|---|---|---|
| ch02_01_ngram_lm.ipynb | n-gram으로 본 언어모델 | bigram 확률과 간단한 생성을 확인함 | {VIDEO_URL_ch02_01} |
| ch02_02_local_vs_api.ipynb | 로컬과 API 비교 | 토큰 단가와 GPU 전력·장비 비용을 계산함 | {VIDEO_URL_ch02_02} |
| ch02_03_bpe_from_scratch.ipynb | BPE 직접 구현 | 작은 코퍼스에서 병합 과정을 따라감 | {VIDEO_URL_ch02_03} |
| ch02_04_sentencepiece_korean.ipynb | 한국어 토큰 수 | SentencePiece 학습과 미학습 문장의 `<unk>`를 확인함 | {VIDEO_URL_ch02_04} |
| ch02_05_gemma_tokenizer.ipynb | Gemma와 Kanana 토크나이저 | 특수 토큰과 채팅 템플릿 결과를 비교함 | {VIDEO_URL_ch02_05} |

## 파일 목록과 실행 순서

1. `ch02_01_ngram_lm.ipynb`
2. `ch02_02_local_vs_api.ipynb`
3. `ch02_03_bpe_from_scratch.ipynb`
4. `ch02_04_sentencepiece_korean.ipynb`
5. `ch02_05_gemma_tokenizer.ipynb`

저장소 루트에서 아래를 실행함.

```
uv sync --group base --group hf
uv run jupyter lab
```

각 노트북은 Restart & Run All로 위에서부터 실행함. `ch02_04`는 실행 중 `output/spm_corpus.txt`와 `output/spm_*.model`, `output/spm_*.vocab`을 만듦.

## 필요한 모델과 데이터

- `ch02_01`, `ch02_02`: 모델 없음. 노트북 안에 직접 작성한 짧은 한국어 문장
- `ch02_02` 단가 출처는 노트북 끝 참고 자료에 있음. 출처 단가 확인일은 2026-12-22임. 환율, PC 부가 전력, GPU 제외 본체 가격, 로컬 생성 속도는 가정값임
- `ch02_02` 전기요금은 주택용 1구간 전력량요금만 넣은 값이고 기본요금, 다른 구간, 부가 요금은 뺌
- `ch02_03`, `ch02_04`: 노트북 안에 직접 작성한 짧은 문장
- `ch02_05`: Hugging Face `unsloth/gemma-3-270m-it`, `kakaocorp/kanana-1.5-2.1b-instruct-2505` 토크나이저
- 내려받기 절차(폐쇄망에 넣기 전, 인터넷이 되는 준비 PC에서 수행)
  1. `hf download unsloth/gemma-3-270m-it` 로 캐시에 받음
  2. `hf download kakaocorp/kanana-1.5-2.1b-instruct-2505` 로 캐시에 받음
  3. 캐시 폴더를 실행 PC로 옮김
  4. `HF_HOME`을 정하고 `hf download`로 받으면 `HF_HOME/hub`에 저장됨. 모델 폴더가 바로 들어 있는 캐시를 쓰면 `HF_HUB_CACHE`로 지정함
- 실행 시점에는 인터넷에 접속하지 않음. `local_files_only=True`로 캐시만 읽음. 경로는 라이브러리 기본 규칙(`HF_HUB_CACHE`, 없으면 `HF_HOME/hub`)을 따름

## 실행 시간과 GPU 메모리

- 측정 환경: Windows 11, Python 3.13, RTX 4060 8GB. 토크나이저만 쓰므로 이 장은 GPU를 쓰지 않음
- `uv run jupyter nbconvert --to notebook --execute --inplace` 기준
- ch02_01: 약 16초, GPU 메모리 증가 없음
- ch02_02: 약 11~13초, GPU 메모리 증가 없음
- ch02_03: 약 15초, GPU 메모리 증가 없음
- ch02_04: 약 18초, GPU 메모리 증가 없음
- ch02_05: 약 21~23초, GPU 메모리 증가 없음
- CPU만 있어도 같은 순서로 실행됨
