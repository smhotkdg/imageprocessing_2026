# 신호등 색 검출 실습 (AI와 함께, 원본 데이터를 확인하며)

## 파일
| 파일 | 용도 |
|---|---|
| `tl_color_lab.ipynb` | **학생용**. 미션(AI 코드 붙여 넣기)·원본 확인 관문·기록 카드가 비어 있음 |
| `tl_color_lab_lecture.ipynb` | **강의용**. 모든 미션 코드, 관문 값, 기록 예시가 채워진 실행본. `INSTRUCTOR_MODE = True`라 잠금 없이 끝까지 실행 |
| `tl_color_lab_with_answers.ipynb` | 학생용 각 칸 바로 아래에 정답 칸이 붙은 연습용 (강의 준비·조교용) |
| `data/examples/` | 예제 사진 4장 + AIHub 형식으로 직접 만든 라벨(json) |
| `data/video/drive_demo.mp4` | 예제 사진으로 만든 가상 주행 영상(120프레임, 10fps) + 프레임별 정답 json |
| `data/my_photos/` | 학생이 찍은 사진을 넣는 곳 (라벨 없음, 눈으로 확인하는 추가 테스트) |

## 실행
```
pip install numpy "opencv-python>=4.8,<5" matplotlib pandas
jupyter lab
```
노트북을 이 폴더(README가 있는 곳)에서 엽니다. 결과 그림·기록은 `report/` 폴더에 쌓이고, 관문 통과 기록은 `report/gates.json`에 남습니다. 처음부터 다시 하려면 `report/` 폴더를 지우세요.

## AIHub 데이터로 바꾸기
1. AIHub에서 받은 사진(.jpg)과 라벨(.json)을 한 폴더(예: `data/aihub/`)에 같은 이름으로 넣습니다.
2. 노트북 설정 셀에서 `DATA_DIR = 'data/aihub'`로 바꿉니다.
3. **예제 라벨은 강의자가 AIHub 형식을 예상해 만든 것입니다.** 실제 AIHub json의 필드 이름이 다르면 미션 2(`load_dataset`)와 검증용 참고 구현이 맞지 않습니다. 관문 G1에서 원본 json을 먼저 확인하세요. 이 과정 자체가 실습 내용입니다.
4. 학습/테스트는 파일 이름의 영상 구간(`ND_0009` 등) 단위로 나눕니다(4개 구간 중 1개가 테스트).
5. 후보 크기 기준(`a_min=40`, `a_max=800`)은 1920×1080 사진 기준입니다. 해상도가 다르면 파트 6의 표에서 진짜 후보의 `area`를 보고 조정하세요.
6. 영상: AIHub 프레임이 연속 사진이면 파트 8의 `frames_to_video(폴더, 'data/video/aihub.mp4')`로 mp4를 만들고 `VIDEO_PATH`를 바꿉니다. 프레임별 정답이 없으면 `VIDEO_TRUTH = None`으로 두세요(관문 G14는 정답 비교 없이 통과).
