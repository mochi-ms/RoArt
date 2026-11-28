# RoArt

Roblox **Podiums** 화이트보드 전용 고퀄리티 · 고속 · 무버그 자동 드로잉 스튜디오입니다.

단순 점찍기 방식이나 고정 브러시 매크로와 달리, **가상 캔버스 잔차 시뮬레이션(Multi-Scale Coarse-to-Fine)** 과 **60FPS 프레임 동기화 Win32 `SendInput` 엔진**을 결합해 사진과 거의 흡사한 고퀄리티 그림을 1~5분 내에 선 이어짐 버그 없이 그려줍니다.

---

## 주요 기능

- **사진 → 일러스트 스타일 변환 스튜디오**
  - `원본` · `애니화 (Kuwahara + XDoG)` · `유화 (Kuwahara Impasto)` · `수채화` · `잉크 스케치`
  - 밝기 · 대비 · 채도 · 선명도 · 윤곽선 비중 실시간 조절 및 `채우기 / 맞춤 / 늘리기` 프레이밍
- **4종 고속 멀티 브러시 드로잉 엔진 (`3 ~ 60` 브러시 지원)**
  - **멀티 페인터 (Hertzmann Curved Strokes + 잔차 디테일 보강)**: 배경 페인트통 → 큰 붓 → 중간 붓 → 얇은 붓(`3`)으로 사람 눈에 띄는 윤곽/디테일에 획을 집중 투자
  - **벡터 애니 (Region-Fill + Crisp Lineart)**: 넓은 색면은 굵은 붓으로 빠르게 채우고, 깔끔한 XDoG/Canny 잉크 선화를 마지막에 마감
  - **정밀 RLE**: 다중 브러시 수평/수직 연속 스캔라인 압축으로 최고 PSNR/SSIM 재현
  - **고속 스케치**: 20~60초 만에 완성하는 잉크 선화 + 해칭 모드
- **선 이어짐 버그 0% — 60FPS 프레임 동기화 Win32 엔진**
  - 네이티브 `SendInput` + `timeBeginPeriod(1)` 고정밀 타이머(`±0.004ms`)
  - 매 획 종료(`LeftUp`) 후 반드시 로블록스 1프레임(`≥ 20~24ms`) 이상 제자리 정착 후 이동하여 선이 쭉 이어지는 현상을 구조적으로 차단
  - **Podiums 헥스(`#000000`) 입력** 및 **역방향 Hue HSV 직접 클릭** 양쪽 지원
- **Podiums 버튼 충돌 이중 차단 (Safe-Zone Protection)**
  - 캔버스 내부에 떠 있는 `실행취소/다시실행`, `빨간 휴지통/닫기`, `브러시 슬라이더(3~60)`, `연필/지우개/페인트통` 영역을 엔진 클리핑 + 실행기 하드웨어 가드레일로 이중 보호
  - `안전 영역 안쪽 완전 배치` 옵션으로 버튼 간섭 없이 그림 전체를 중앙 안전 영역 안에 깔끔하게 맞추는 것도 가능
- **원클릭 Podiums 자동 감지 & 수동 캘리브레이션 오버레이**
  - 4배 확대 돋보기(Loupe)가 포함된 전체 화면 캘리브레이터 및 해상도별 프로필 저장
  - 실시간 전/후 비교 슬라이더(Split View) · 획 재생 스크러버 · 플로팅 미니 HUD · 글로벌 단축키(`F7` 일시정지/재개, `F8` 즉시 중단)

---

## 빠른 실행

### 1. 바탕화면 실행 파일 (`RoArt.exe`)
바탕화면의 `RoArt.exe`를 더블클릭하면 별도 설치 없이 바로 실행됩니다.

### 2. 소스에서 직접 실행
```bash
git clone https://github.com/mochi-ms/RoArt.git
cd RoArt
run.bat
```

또는 Python 가상환경으로 실행:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=src
python -m roart.main
```

### 3. Windows 단독 실행파일(`.exe`) 빌드
```bash
.venv\Scripts\python.exe scripts/build_exe.py
```

---

## 단축키

| 단축키 | 동작 |
| --- | --- |
| `F7` | 그리기 일시정지 / 재개 |
| `F8` | 즉시 긴급 중단 (마우스 자동 해제) |
| 마우스 급이동 | 사용자 개입 감지 자동 일시정지 (Failsafe) |
