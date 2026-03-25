import cv2, dlib 
import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects

descs = np.load('img/descs.npy', allow_pickle=True).item() 

# 얼굴 탐지 모델
detector = dlib.get_frontal_face_detector() 
# 얼굴 랜드마크 탐지 모델
sp = dlib.shape_predictor('models/shape_predictor_68_face_landmarks.dat') 
# 얼굴 인식 모델 (벡터)
facerec = dlib.face_recognition_model_v1('models/dlib_face_recognition_resnet_model_v1.dat')



# 새 영상 입력
video_path = 'img/matrix_video_3.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
  exit()



# 출력 비디오 파일 설정 부분

# 해상도 파악
  # 성공 여부, 프레임 (성공 여부는 안 씀)
  # img_bgr의 shape => 높이, 너비, 채널
_, img_bgr = cap.read() 

#padding_size = 0
resized_width = 900

video_size = (resized_width, int(img_bgr.shape[0] * resized_width // img_bgr.shape[1]))
output_size = (resized_width, int(img_bgr.shape[0] * resized_width // img_bgr.shape[1]))

# fourcc를 이용해 코덱 지정 (mp4v = MPEG-4)
fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
# cap.get(cv2.CAP_PROP_FPS) : 원본과 동일한 FPS 유지
writer = cv2.VideoWriter('%s_output.mp4' % (video_path.split('.')[0]), fourcc, cap.get(cv2.CAP_PROP_FPS), output_size)



while True:
  ret, img_bgr = cap.read()
  if not ret:
    break

  # BGR(openCV에서 읽으면) -> RGB(dlib에 사용될)
  img_bgr = cv2.resize(img_bgr, video_size)
  img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

  # 얼굴 탐지
  dets = detector(img_rgb, 1)


  # 탐지된 얼굴마다 반복하면서,sp(얼굴 위치 정보 & 랜드마크 정보 추출) + facerec
  for k, d in enumerate(dets):

    shape = sp(img_rgb, d)
    face_descriptor = facerec.compute_face_descriptor(img_rgb, shape)

    # 기본값 세팅 (여기서 0,0,255는 빨강)
    last_found = {'name': 'unknown', 'dist': 0.6, 'color': (0,0,255)}

    for name, saved_desc in descs.items():
      dist = np.linalg.norm([face_descriptor] - saved_desc, axis=1)

      if dist < last_found['dist']:
        last_found = {'name': name, 'dist': dist, 'color': (255,255,255)}

    cv2.rectangle(img_bgr, pt1=(d.left(), d.top()), pt2=(d.right(), d.bottom()), color=last_found['color'], thickness=2)
    cv2.putText(img_bgr, last_found['name'], org=(d.left(), d.top()), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=1, color=last_found['color'], thickness=2)

  # 결과 프레임을 비디오 파일로 저장
  writer.write(img_bgr)

  cv2.imshow('img', img_bgr)
  if cv2.waitKey(1) == ord('q'):
    break

# 리소스 해제
cap.release()
writer.release()
