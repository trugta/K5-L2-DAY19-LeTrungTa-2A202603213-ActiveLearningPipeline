# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh, gồm 82 box car, 8 box truck và 5 box pedestrian, tổng cộng 95 bounding box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi sử dụng lệnh `py tools/al.py init --seed 13` để chọn 20 ảnh trải đều các đoạn ghi. Mục đích là tạo tập dữ liệu huấn luyện ban đầu đa dạng về bối cảnh và hạn chế việc tập trung quá nhiều vào một đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn:** Trong quá trình gán nhãn, tôi kiểm tra các bounding box có chiều cao dưới 16 px theo yêu cầu của công cụ và kiểm tra trạng thái đã duyệt trước khi import. Một số ảnh phải kiểm tra lại là `d19_214.jpg`, `d19_253.jpg` và `d19_174.jpg`.

Tôi hoàn thành và commit bộ test trước khi huấn luyện để đảm bảo tính nhất quán khi đánh giá model qua các vòng.

Cấu hình huấn luyện gồm 50 epochs, image size 640, batch size 8, freeze 23, optimizer AdamW, learning rate 0.001 và seed 19.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.673 | 0.776 | 0.800 | 0.788 | 0.849 | 0.337 | 0.833 |
| round0 | 20 | 0.696 | 0.866 | 0.747 | 0.802 | 0.903 | 0.550 | 0.633 |
| round1 | 35 | 0.690 | 0.902 | 0.779 | 0.836 | 0.920 | 0.649 | 0.500 |
| round2 | 50 | 0.634 | 0.835 | 0.800 | 0.817 | 0.905 | 0.679 | 0.319 |

Round0 đạt mAP50 cao nhất là 0.696. Round1 đạt Precision và F1 cao nhất, lần lượt là 0.902 và 0.836. Round2 đạt AP50 của lớp truck cao nhất là 0.679.

Tôi nhận thấy khi tăng số lượng ảnh huấn luyện, khả năng nhận diện truck được cải thiện nhưng khả năng nhận diện pedestrian lại giảm. Điều này cho thấy việc bổ sung dữ liệu chưa chắc làm tăng hiệu quả nhận diện đồng đều giữa các lớp.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 51 / 1 / 1 / 3 / 5 | `d19_207.jpg`: uncertainty 0.9342, có 5 box dự đoán tại ngưỡng confidence 0.05. Model có độ bất định cao; có thể liên quan đến các dự đoán thiếu chắc chắn. |
| round2 | 15/15 | 36 / 1 / 1 / 3 / 2 | `d19_271.jpg`: uncertainty 0.6630, có 5 box dự đoán tại ngưỡng confidence 0.05. Model vẫn còn phân vân khi dự đoán các đối tượng trong ảnh. |

Một số ảnh bất định khác:

- Round1: `d19_043.jpg` (0.8946), `d19_129.jpg` (0.8782).
- Round2: `d19_237.jpg` (0.6472), `d19_008.jpg` (0.5654).

Nguyên nhân cụ thể về mặt hình ảnh của các mẫu bất định trên chưa được xác nhận vì tôi chưa đối chiếu trực tiếp ảnh gốc với từng dự đoán.

Qua hai vòng active learning, tôi đã duyệt đủ 30/30 ảnh, giữ nguyên 87 box, chỉnh sửa 2 box, đổi lớp 2 box, thêm 6 box và xóa 7 box.

Phần lớn các bounding box được model đề xuất có thể giữ nguyên, giúp giảm thao tác vẽ box thủ công. Tuy nhiên, tôi vẫn cần kiểm tra lại các dự đoán để tránh đưa nhãn sai hoặc thiếu nhãn vào tập huấn luyện.

## 4. Phân tích

### So sánh model sau train với baseline COCO

| Chỉ số | Baseline | Round2 | Chênh lệch |
|---|---:|---:|---:|
| mAP50 | 0.673 | 0.634 | -0.039 |
| Precision | 0.776 | 0.835 | +0.059 |
| Recall | 0.800 | 0.800 | 0.000 |
| F1 | 0.788 | 0.817 | +0.029 |
| AP50 car | 0.849 | 0.905 | +0.056 |
| AP50 truck | 0.337 | 0.679 | +0.342 |
| AP50 pedestrian | 0.833 | 0.319 | -0.514 |

Sau khi huấn luyện với 50 ảnh, model cải thiện khả năng phát hiện car và truck so với baseline. Precision tăng từ 0.776 lên 0.835 và F1 tăng từ 0.788 lên 0.817.

Tuy nhiên, mAP50 tổng thể giảm từ 0.673 xuống 0.634 do kết quả của lớp pedestrian giảm mạnh.

Kết quả phát hiện chi tiết của Round2:

| Class | Ground truth | TP | FP | FN | AP50 |
|---|---:|---:|---:|---:|---:|
| car | 82 | 73 | 13 | 9 | 0.905 |
| truck | 8 | 3 | 2 | 5 | 0.679 |
| pedestrian | 5 | 0 | 0 | 5 | 0.319 |
| Tổng | 95 | 76 | 15 | 19 | — |

### Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?

Truck là lớp cải thiện nhiều nhất, với AP50 tăng từ 0.337 lên 0.679, tương đương tăng 34.2 điểm phần trăm.

Pedestrian là lớp có kết quả kém nhất, với AP50 giảm từ 0.833 xuống 0.319. Tại ngưỡng confidence 0.25, model không phát hiện đúng pedestrian nào trong tổng số 5 pedestrian của bộ test.

Phân bố bounding box trong tập huấn luyện:

| Vòng | Car | Truck | Pedestrian |
|---|---:|---:|---:|
| round0 | 35 | 7 | 0 |
| round1 | 50 | 6 | 0 |
| round2 | 37 | 2 | 2 |
| Tổng | 122 | 15 | 2 |

Trong tổng số 139 bounding box huấn luyện, car chiếm 87.77%, truck chiếm 10.79% và pedestrian chỉ chiếm 1.44%.

Tôi cho rằng sự mất cân bằng dữ liệu là một nguyên nhân có thể dẫn đến kết quả này. Hai vòng huấn luyện đầu tiên không có nhãn pedestrian, trong khi vòng cuối chỉ bổ sung thêm 2 box.

Model có thể đã thích nghi tốt hơn với dữ liệu phương tiện giao thông nhưng suy giảm khả năng nhận diện pedestrian đã học từ weight COCO ban đầu. Đây là dấu hiệu có thể liên quan đến hiện tượng catastrophic forgetting, tuy nhiên cần thêm thí nghiệm để xác nhận.

### Lỗi theo ID ảnh

**Ví dụ bỏ sót – False Negative:**

- ID ảnh: `d19_253.jpg`.
- Đối tượng: pedestrian.
- Hiện tượng: Trong ảnh preview, các pedestrian ở khu vực vỉa hè bên phải có bounding box ground truth màu xanh nhưng không có bounding box dự đoán màu đỏ tương ứng.
- Dẫn chứng: File `test_predictions.csv` của ảnh này chỉ có các dự đoán car và truck, không có pedestrian tại ngưỡng confidence từ 0.25.
- Giả thuyết: Pedestrian có kích thước tương đối nhỏ, nằm xa camera và số lượng mẫu pedestrian trong tập huấn luyện quá ít.

**Ví dụ nhận nhầm – False Positive:**

- ID ảnh: `d19_253.jpg`.
- Đối tượng: car.
- Hiện tượng: Model dự đoán một box car ở khu vực bên phải ảnh với confidence 0.6354. Trong ảnh preview, box đỏ này không có box ground truth màu xanh tương ứng rõ ràng.
- Giả thuyết: Model có thể phát hiện một phương tiện không thuộc phạm vi đối tượng được gán nhãn hoặc chưa phân biệt tốt các đối tượng trong khu vực nền.
- Đây là trường hợp nghi ngờ False Positive dựa trên preview; cần đối chiếu tọa độ với nhãn test để xác nhận chính xác.

Theo `metrics.json`, model có tổng cộng 15 False Positive và 19 False Negative. Riêng lớp pedestrian có FP = 0 và FN = 5.

### Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?

Ở vòng 0, tôi chọn ảnh trải đều các đoạn ghi để tạo tập dữ liệu huấn luyện ban đầu có tính đa dạng.

Ở round1 và round2, model lựa chọn ảnh dựa trên độ bất định của kết quả dự đoán. Phương pháp này giúp tập trung công sức gán nhãn vào những mẫu mà model chưa xử lý chắc chắn.

Ví dụ, ảnh `d19_207.jpg` được chọn cho round1 có uncertainty 0.9342, trong khi ảnh `d19_271.jpg` được chọn cho round2 có uncertainty 0.6630.

Tuy nhiên, phương pháp lựa chọn ảnh dựa trên độ bất định chưa đảm bảo cân bằng giữa các lớp. Sau hai vòng active learning, số lượng pedestrian trong tập huấn luyện vẫn rất thấp.

Tôi nhận thấy nên kết hợp uncertainty sampling với tiêu chí đa dạng dữ liệu và cân bằng lớp để nâng cao hiệu quả của active learning.

## 5. Giới hạn

### Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?

Bộ test chỉ gồm 30 ảnh từ ba đoạn ghi nên chưa thể đại diện đầy đủ cho các tình huống giao thông thực tế.

Các ảnh trong cùng một đoạn ghi có thể tương đồng về góc nhìn, điều kiện ánh sáng và bối cảnh. Ngoài ra, bộ test có sự mất cân bằng giữa các lớp, với 82 car, 8 truck và chỉ 5 pedestrian.

Do số lượng pedestrian và truck ít, một vài dự đoán sai cũng có thể ảnh hưởng đáng kể đến kết quả đánh giá của từng lớp.

Vì vậy, tôi chỉ sử dụng các chỉ số trên để so sánh model trong phạm vi bài lab, chưa thể khẳng định khả năng tổng quát hóa của model trên dữ liệu thực tế.

### Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?

Tôi dừng ở round2 sau khi hoàn thành hai vòng active learning và huấn luyện với tổng cộng 50 ảnh. Weight của round2 được lưu tại `models/final.pt`.

Kết quả cho thấy model cải thiện khả năng phát hiện truck nhưng mAP50 tổng thể giảm do lớp pedestrian có kết quả thấp. Việc tiếp tục tăng số lượng ảnh mà không kiểm soát phân bố các lớp có thể không giải quyết được vấn đề này.

Nếu có thêm hai giờ, tôi sẽ:

- Ưu tiên lựa chọn và gán nhãn thêm ảnh có pedestrian.
- Kết hợp uncertainty sampling với tiêu chí cân bằng lớp.
- Kiểm tra các trường hợp False Positive và False Negative trong tập test để hiểu nguyên nhân lỗi, không đưa ảnh test vào tập train.
- Thực hiện thêm round3 với dữ liệu được bổ sung có chủ đích.
- Đánh giá lại mAP50, F1 và AP50 của từng lớp để so sánh với các vòng trước.

Qua bài lab này, tôi nhận thấy active learning giúp giảm thao tác gán nhãn thủ công nhờ tận dụng các pre-label của model. Tuy nhiên, hiệu quả của phương pháp không chỉ phụ thuộc vào số lượng ảnh mà còn phụ thuộc vào chất lượng nhãn, chiến lược lựa chọn ảnh và sự cân bằng giữa các lớp.