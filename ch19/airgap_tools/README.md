# airgap_tools

폐쇄망에 반입한 폴더의 파일 목록을 만들고, 해시로 대조하고, 휠 METADATA의 라이선스 표기를 모음. 표준 라이브러리만 씀.

## 실행

```text
cd ch19/airgap_tools
uv sync
uv run python -m airgap_tools manifest --root <반입폴더> --out <목록.json>
uv run python -m airgap_tools verify --root <반입폴더> --manifest <목록.json>
uv run python -m airgap_tools licenses --wheels <휠폴더>
uv run python -m unittest discover -s tests -v
```

- `manifest`: 폴더의 파일 경로, 크기, sha256을 JSON으로 저장함
- `verify`: 목록과 실제 파일을 대조함. 바뀜, 빠짐, 추가됨, 폴더 밖 경로가 있으면 종료 코드 1을 냄
- `licenses`: 휠 METADATA에서 이름, 버전, 라이선스를 읽어 표로 만듦. 표기가 없으면 `확인 필요`로 적음

## 해시와 경로

- 큰 모델 파일도 1 MiB씩 나눠 읽음
- 목록에 적힌 경로가 대상 폴더 밖을 가리키면 거절함
- 목록 파일은 반입 폴더 밖에 두는 것이 좋음. 폴더 안에 두면 다음 목록에 자기 자신이 들어갈 수 있음

## 목록과 파일을 함께 바꾸면

- 파일과 해시 목록을 같이 바꾸면 이 도구만으로는 찾지 못함
- 목록 파일 자체의 sha256을 다른 경로(종이, 다른 매체, 별도 메일)로 전달해야 함
- 받은 쪽에서 목록 파일 해시를 먼저 대조한 뒤 `verify`를 실행함

## 라이선스

- 이 표는 METADATA에 적힌 글자를 모은 것임
- 자동 판정은 법률 검토를 대신하지 않음
- 표기가 있어도 사용 조건은 원문 라이선스와 기관 규정을 따로 확인해야 함

## 시험

`tests/`는 unittest로 정상, 바뀜, 빠짐, 추가됨, 폴더 밖 경로를 다룸.
