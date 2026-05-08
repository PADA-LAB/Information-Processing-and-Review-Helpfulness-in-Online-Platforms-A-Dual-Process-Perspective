from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch

# 기본 모델 ID
model_id = "SamLowe/roberta-base-go_emotions"

# 모델과 토크나이저 로드
model = AutoModelForSequenceClassification.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(model_id)
from transformers import pipeline
import pandas as pd
import torch
import numpy as np
from typing import List, Dict
import re
# -1 ~ 1 을 0 ~ 1로 변환
def scale_to_one(x):
    return (x + 1) / 2

def scale_to_five(x):
    # x * 4: 0~1의 범위를 0~4로 변환
    # + 1: 0~4의 범위를 1~5로 변환
    return (x * 4) + 1

def calculate_va_scores(emotion_results, va_df):
    """
    감정 분석 결과를 바탕으로 VA 점수를 계산합니다.

    Args:
        emotion_results (list): 감정 분석 결과 리스트
        va_df (pd.DataFrame): VA 점수가 저장된 데이터프레임

    Returns:
        tuple: (valence 점수, arousal 점수)
    """
    if emotion_results is None:
        return None, None

    weighted_valence = 0
    weighted_arousal = 0
    total_weight = 0

    for emotion in emotion_results:
        label = emotion['label']
        score = emotion['score']

        # VA 값 찾기
        va_row = va_df[va_df['emotion'] == label]
        if not va_row.empty:
            if not pd.isna(va_row['valence'].iloc[0]) and not pd.isna(va_row['arousal'].iloc[0]):
                weighted_valence += va_row['valence'].iloc[0] * score
                weighted_arousal += va_row['arousal'].iloc[0] * score
                total_weight += score

    if total_weight > 0:
        return weighted_valence / total_weight, weighted_arousal / total_weight
    return None, None

def calculate_va_scores(emotion_results, va_df):
    """
    감정 분석 결과를 바탕으로 VA 점수를 계산합니다.
    """
    if emotion_results is None:
        return None, None

    weighted_valence = 0
    weighted_arousal = 0
    total_weight = 0

    for emotion in emotion_results:
        label = emotion['label']
        score = emotion['score']

        va_row = va_df[va_df['emotion'] == label]
        if not va_row.empty:
            if not pd.isna(va_row['valence'].iloc[0]) and not pd.isna(va_row['arousal'].iloc[0]):
                weighted_valence += va_row['valence'].iloc[0] * score
                weighted_arousal += va_row['arousal'].iloc[0] * score
                total_weight += score

    if total_weight > 0:
        return weighted_valence / total_weight, weighted_arousal / total_weight
    return None, None

def analyze_emotions_df(df, text_column, model, tokenizer, va_scores_file, max_length=512, batch_size=8):
    """
    데이터프레임의 텍스트를 분석하여 VA 값을 계산합니다.
    """
    va_df = pd.read_csv(va_scores_file)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    classifier = pipeline(
        task="text-classification",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
        top_k=None,
        function_to_apply="sigmoid",
        truncation=True,
        max_length=max_length,
        batch_size=batch_size
    )

    va_scores = []

    for text in df[text_column]:
        try:
            if pd.isna(text) or text == "":
                va_scores.append((None, None))
                continue

            text = str(text).strip()
            encoded_length = len(tokenizer.encode(text))

            if encoded_length > max_length:
                chunks = split_text(text, max_length, tokenizer)
                chunk_results = classifier(chunks)

                # 청크들의 평균 점수 계산
                all_labels = set()
                for chunk in chunk_results:
                    for emotion in chunk:
                        all_labels.add(emotion['label'])

                combined_scores = {label: [] for label in all_labels}
                for chunk in chunk_results:
                    for emotion in chunk:
                        combined_scores[emotion['label']].append(emotion['score'])

                final_results = [
                    {
                        'label': label,
                        'score': np.mean(scores)
                    }
                    for label, scores in combined_scores.items()
                ]

                final_results.sort(key=lambda x: x['score'], reverse=True)
                valence, arousal = calculate_va_scores(final_results, va_df)
            else:
                results = classifier(text)
                valence, arousal = calculate_va_scores(results[0], va_df)

            va_scores.append((valence, arousal))

        except Exception as e:
            print(f"Error processing text: {str(e)}")
            print(f"Text preview: {text[:100]}...")
            va_scores.append((None, None))

    # VA 점수만 추가
    df['valence'] = [va[0] for va in va_scores]
    df['arousal'] = [va[1] for va in va_scores]

    return df

def split_text(text: str, max_length: int, tokenizer) -> List[str]:
    encoded = tokenizer.encode(text)
    if len(encoded) <= max_length:
        return [text]

    sentences = re.split('(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence_tokens = len(tokenizer.encode(sentence))

        if current_length + sentence_tokens <= max_length:
            current_chunk.append(sentence)
            current_length += sentence_tokens
        else:
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_length = sentence_tokens

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks
# 데이터프레임 준비
df = pd.read_csv(r'C:\Users\Administrator\Desktop\PADA_LAB\sentimnet\emotion_va_scores.csv')

# 감정 분석 실행
results_df = analyze_emotions_df(
    df=df,
    text_column='Review_Text',
    model=model,
    tokenizer=tokenizer,
    va_scores_file='/content/drive/MyDrive/sentiment_data/emotion_va_scores.csv'  # VA 점수가 있는 CSV 파일
)

