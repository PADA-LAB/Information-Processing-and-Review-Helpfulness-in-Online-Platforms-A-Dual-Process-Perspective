# Information Processing and Review Helpfulness in Online Platforms: A Dual-Process Perspective

This repository contains the official implementation for the research project analyzing and predicting **Review Helpfulness** through the lens of **Dual-Process Theory**. The study distinguishes consumer cognitive processes into **Systematic** and **Heuristic** cues to analyze how their influence varies across platform types (**Product vs. Service**) and offering forms (**Tangible vs. Intangible**).



# 1. Project Summary

## Theoretical Framework

### Cognitive Models
This research applies the psychological **dual-processing model**, distinguishing between:

- **System 1**: Fast, intuitive, heuristic-based processing  
- **System 2**: Slow, analytical, systematic-based processing  

### Information Processing
The framework models review helpfulness as a two-stage cognitive process:

- **Heuristic cues** primarily influence **review visibility** (gatekeeping stage)
- **Systematic cues** determine **evaluative judgments** after exposure



## Methodology

### Latent Construct Estimation
- Formative **PLS-SEM** (using **SmartPLS 4**) transforms observable review features into latent cognitive processing scores.

### Advanced Count Modeling
- Uses **Multilevel Zero-Inflated Negative Binomial (ZINB) regression**
- Addresses:
  - Extreme zero-inflation
  - Overdispersion
  - Hierarchical platform structures

### Large-scale Validation
Validated using approximately **400,000 reviews** from:

- Amazon
- Booking.com
- Audible
- Coursera



# 2. System Architecture

The research models review characteristics through two distinct cognitive processing routes:



## (1) Systematic Processing (System 2)

### Content Depth
- Measures semantic density
- Counts content words excluding stopwords

### Content Breadth
- Quantifies topical diversity
- Uses **Kullback-Leibler (KL) divergence**
- Based on **NMF topic modeling**

### Readability
- Uses **Flesch Reading Ease (FRE)** index

### Emotional Neutrality
- Extracted using **RoBERTa-base-go-emotions**
- Computes **Arousal scores**
- Lower emotional intensity implies higher analytical credibility


## (2) Heuristic Processing (System 1)

### Rating Deviation
- Absolute difference between:
  - Individual review rating
  - Product/service average rating

### Review/Title Length
- Peripheral cue for reviewer effort and perceived thoroughness

### Recency
- Captures temporal visibility bias
- Measures review age relative to data collection time



# 3. Repository Structure

The repository is organized to ensure the full reproducibility of the multi-stage analytical framework.

- **feature_engineering/**: Python scripts for comprehensive feature engineering.  
  Contains code for generating all research features from the original raw datasets.  

- **data/**: Repository for all datasets used in the study.
  - **cleaned data**: Cleaned CSV files prepared by removing missing entries, empty strings, and non-English reviews to ensure data quality.
  - **latent data**: Construct scores (e.g., Systematic and Heuristic cues) extracted from SmartPLS 4 using the PLS-SEM algorithm, which serve as input for the final ZINB and Multilevel regression models.

- **r_scripts/**: R scripts for statistical inference.  
  Implementation of Standard ZINB and Multilevel (Hierarchical) ZINB models.  
  Code for model comparison (BIC, Log-likelihood) and $R^2$ calculation.


# 4. Technical Requirements

## Prerequisites

- **Python**: 3.9.12 (Tested version)  
- **R**: 4.2 or higher (For statistical modeling via Multilevel ZINB)  

---

## Python Environment Setup

We recommend using a virtual environment to manage dependencies and ensure reproducibility.

```bash
# 1. Create a virtual environment named 'Review_helpfulness'
python -m venv Review_helpfulness

# 2. Activate the virtual environment
# Windows:
.\Review_helpfulness\Scripts\activate

# macOS/Linux:
source Review_helpfulness/bin/activate

# 3. Install required Python packages
pip install -r requirements.txt

# 4. Download NLTK stopwords
python -c "import nltk; nltk.download('stopwords')"