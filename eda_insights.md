# Tổng hợp EDA cho train.json và valid.json

## Tổng quan
- Train có 95,400 dòng; valid có 1,000 dòng; cả hai cùng có 7 cột gốc song ngữ và 8 nhãn `type`.
- Sau khi sinh feature phục vụ EDA, mỗi bảng có 53 cột. Số original_question_en duy nhất là 12,781 ở train và 945 ở valid.
- Số query_en duy nhất là 58,530 ở train và 990 ở valid, cho thấy query đã đa dạng hơn original question rất nhiều.

## Chất lượng dữ liệu
- Không có giá trị thiếu hoặc chuỗi rỗng ở bất kỳ cột gốc nào trong cả train và valid.
- Không có duplicate full-row nào trong cả hai split.
- Duplicate theo original_question_en rất cao ở train: 94,249 dòng nằm trong các nhóm trùng, trong khi duplicate theo query_en thấp hơn (53,658 dòng).
- Câu trả lời tiếng Anh được chuẩn hóa mạnh: 100% chứa cú pháp 'The answer is:'. Tiếng Việt kém đồng nhất hơn, tỷ lệ có cụm 'đáp án' chỉ khoảng 74.76% ở train và 73.60% ở valid.

## Phân bố nhãn và cấu trúc augmentation
- Tỷ trọng family rất ổn định giữa hai split: train gồm 61.49% GSM và 38.51% MATH; valid gồm 62.50% GSM và 37.50% MATH.
- Variant cũng khá cân bằng: train có AnsAug 37.47%, Rephrased 34.07%, FOBAR 14.35% và SV 14.11%.
- Độ lệch type lớn nhất giữa valid và train chỉ vào khoảng 1.69 điểm phần trăm (GSM_FOBAR).
- Mỗi original_question_en ở train sinh trung bình 7.46 dòng và 2.60 type; giá trị lớn nhất là 38 dòng cho cùng một bài gốc.
- Valid ít augmentation hơn hẳn: trung bình 1.06 dòng và 1.04 type mỗi bài gốc.

## Overlap train/valid và rủi ro leakage
- Mức overlap theo original_question_en rất cao: 912 giá trị, tương đương 96.51% unique original của valid đã xuất hiện trong train.
- Ngược lại, overlap theo query_en gần như bằng 0: 7 giá trị, tương đương 0.71%.
- Nếu xét cặp (original_question_en, type), overlap giảm còn 49.34%, cho thấy valid thường dùng lại bài gốc nhưng không nhất thiết dùng lại cùng một biến thể.

## Hành vi văn bản và độ dài
- Type có query dài nhất theo trung bình là: GSM_FOBAR (326.6), MATH_FOBAR (299.3), GSM_SV (278.5) ký tự.
- Type có response dài nhất theo trung bình là: MATH_FOBAR (1006.8), GSM_SV (823.4), MATH_SV (805.6) ký tự.
- Response tiếng Anh gần như luôn xuống dòng: train 99.60%, valid 99.70%. Response tiếng Việt ít xuống dòng hơn nhiều: train 1.93%, valid 2.20%.
- MATH có mật độ ký hiệu toán cao hơn GSM rõ rệt; tỷ lệ có LaTeX/kiểu [asy] trong original_question_en của MATH cao hơn đáng kể so với GSM, thể hiện ở các cột `*_contains_math` và `has_asy_*`.
- Cặp tương quan mạnh nhất theo feature suy dẫn: response_en_char_len vs response_vi_char_len (pearson, corr=0.983).

## Gợi ý sử dụng dữ liệu
- Đánh giá mô hình nên cảnh giác với leakage mức bài gốc: valid không trùng query với train, nhưng lại trùng rất nhiều original question. Vì vậy, metric trên valid có thể phản ánh năng lực tổng quát hóa theo paraphrase/augmentation hơn là theo bài toán unseen hoàn toàn.
- Các type SV và FOBAR có xu hướng query dài hơn và response dài hơn nhiều, vì thường chèn biến x/unknown variable hoặc giải thích ngược bài toán. Đây là nhóm mẫu có độ khó đọc-hiểu và sinh lời giải cao hơn.
- Độ định dạng response tiếng Anh rất chuẩn hóa, trong khi tiếng Việt nhiều biến thể hơn, các bài toán sequence-to-sequence có thể học pattern đầu ra tiếng Anh dễ hơn nếu không có bước chuẩn hóa thêm cho tiếng Việt.

## EDA tiếng Việt phục vụ fine-tuning
- Rule gộp parse được `gold_answer_vi` cho 99.37% train và 99.50% valid. Rule đơn ổn nhất là Lấy số/biểu thức cuối cùng trong response (98.27% train, 98.30% valid).
- Ba nhóm `answer_type` phổ biến nhất là: Số nguyên (90.55% train, 91.0% valid), Nhiều đáp án (5.32% train, 4.5% valid), Số thập phân (1.69% train, 1.7% valid).
- P95 token ở train lần lượt là query_vi=115.0, response_vi=332.05, prompt+gold_answer_vi=123.0; ở valid là query_vi=117.1, response_vi=373.1, prompt+gold_answer_vi=126.05.
- Type có truncation `prompt+answer >512` cao nhất ở train là MATH_SV (0.78%). Bảng đầy đủ cũng có sẵn cho ngưỡng 768 và 1024 token.
- Overlap theo `original_question_vi` của valid so với train là 96.19% trong khi overlap exact theo `query_vi` là 0.00%. Có 96.20% dòng valid đã thấy bài gốc ở train.
- `response_vi` chứa cụm 'đáp án' ở 74.76% train và 73.60% valid. Parse-fail hay gặp nhất hiện tại là `no_anchor_no_final_expression`.
- Đã lưu bucket metadata của valid vào `valid_vi_bucket_metadata.json` để sau này tách accuracy theo `type`, `answer_type`, `query_token_bucket`, `answer_token_bucket`, `original_seen_in_train` và `same_type_seen_in_train`.
