# =====================================================================
# MODULE: ASSESSMENT SCORING (PHQ-9 & GAD-7)
# Calculate baseline severity levels and create user baseline profile
# =====================================================================

def get_severity_level(score, test_type):
    """
    Phân loại mức độ nghiêm trọng dựa trên tổng điểm.
    
    Args:
        score (int): Raw score từ bài test
        test_type (str): 'PHQ9' hoặc 'GAD7'
    
    Returns:
        tuple: (severity_level_numeric, severity_label)
               - severity_level_numeric: 0-3 (để compare)
               - severity_label: 'Normal', 'Mild', 'Moderate', 'Severe'
    """
    if test_type == "PHQ9":
        # Điểm tối đa PHQ-9: 27
        # Thang: Normal (0-4), Mild (5-9), Moderate (10-14), Severe (15-27)
        if score <= 4:
            return 0, "Normal"
        elif score <= 9:
            return 1, "Mild"
        elif score <= 14:
            return 2, "Moderate"
        else:
            return 3, "Severe"  # Gộp Moderately Severe + Severe thành Severe
    
    elif test_type == "GAD7":
        # Điểm tối đa GAD-7: 21
        # Thang: Normal (0-4), Mild (5-9), Moderate (10-14), Severe (15-21)
        if score <= 4:
            return 0, "Normal"
        elif score <= 9:
            return 1, "Mild"
        elif score <= 14:
            return 2, "Moderate"
        else:
            return 3, "Severe"
    
    else:
        raise ValueError(f"Unknown test type: {test_type}")


def calculate_baseline_profile(phq9_answers, gad7_answers):
    """
    Tính baseline profile dựa trên PHQ-9 và GAD-7 scores.
    Dùng "Max Severity Rule" - lấy mức độ cao nhất giữa 2 bài test.
    
    Args:
        phq9_answers (list): Danh sách 9 điểm (0-3) từ PHQ-9
        gad7_answers (list): Danh sách 7 điểm (0-3) từ GAD-7
    
    Returns:
        dict: Baseline profile chứa:
            - phq9_score: Tổng điểm PHQ-9
            - gad7_score: Tổng điểm GAD-7
            - phq9_level: Mức độ PHQ-9 ('Normal', 'Mild', ...)
            - gad7_level: Mức độ GAD-7
            - primary_issue: 'Depression' hoặc 'Anxiety' (mức độ nào cao hơn)
            - overall_baseline_level: Mức độ chung
            - baseline_level_numeric: Numeric (0-3) để lưu DB
            - risk_level: 'Low', 'Moderate', 'High', 'Critical'
    """
    
    # Tính tổng điểm
    phq9_score = sum(phq9_answers)
    gad7_score = sum(gad7_answers)
    
    # Phân loại mức độ
    phq9_level_num, phq9_label = get_severity_level(phq9_score, "PHQ9")
    gad7_level_num, gad7_label = get_severity_level(gad7_score, "GAD7")
    
    # Quy tắc Max Severity: Lấy mức độ cao nhất + xác định vấn đề chính
    # Special case: Nếu cả hai đều Normal, không cần xác định primary issue
    if phq9_level_num == 0 and gad7_level_num == 0:
        # Cả hai đều Normal
        baseline_level_numeric = 0
        overall_baseline_level = "Normal"
        primary_issue = "None"  # Không có vấn đề chính
    elif phq9_level_num >= gad7_level_num:
        baseline_level_numeric = phq9_level_num
        overall_baseline_level = phq9_label
        primary_issue = "Depression"
    else:
        baseline_level_numeric = gad7_level_num
        overall_baseline_level = gad7_label
        primary_issue = "Anxiety"
    
    # Xác định risk level cho referral
    risk_mapping = {
        0: "Low",
        1: "Moderate",
        2: "High",
        3: "Critical"
    }
    risk_level = risk_mapping[baseline_level_numeric]
    
    return {
        "phq9_score": phq9_score,
        "phq9_score_max": 27,
        "phq9_level": phq9_label,
        "phq9_level_numeric": phq9_level_num,
        
        "gad7_score": gad7_score,
        "gad7_score_max": 21,
        "gad7_level": gad7_label,
        "gad7_level_numeric": gad7_level_num,
        
        "primary_issue": primary_issue,  # 'Depression' or 'Anxiety'
        "overall_baseline_level": overall_baseline_level,  # 'Normal', 'Mild', 'Moderate', 'Severe'
        "baseline_level_numeric": baseline_level_numeric,  # 0-3
        "risk_level": risk_level,  # 'Low', 'Moderate', 'High', 'Critical'
    }


def validate_answers(answers, expected_length):
    """
    Validate nếu mảng câu trả lời đúng format.
    
    Args:
        answers (list): Mảng câu trả lời
        expected_length (int): Số câu hỏi mong muốn
    
    Returns:
        bool: True nếu valid, False nếu không
    """
    if not isinstance(answers, list):
        return False
    
    if len(answers) != expected_length:
        return False
    
    # Check nếu tất cả phần tử đều là 0-3
    if not all(isinstance(x, (int, float)) and 0 <= x <= 3 for x in answers):
        return False
    
    return True


# Example usage (for testing)
if __name__ == "__main__":
    # Test case 1: Normal
    phq9_test = [0, 0, 0, 0, 0, 0, 0, 0, 0]  # Score: 0 (Normal)
    gad7_test = [0, 0, 0, 0, 0, 0, 0]        # Score: 0 (Normal)
    
    result = calculate_baseline_profile(phq9_test, gad7_test)
    print("Test 1 - Normal:")
    print(f"  PHQ-9: {result['phq9_score']}/27 → {result['phq9_level']}")
    print(f"  GAD-7: {result['gad7_score']}/21 → {result['gad7_level']}")
    print(f"  Baseline: {result['overall_baseline_level']}")
    print(f"  Primary Issue: {result['primary_issue']}\n")
    
    # Test case 2: Moderate
    phq9_test2 = [2, 2, 2, 2, 0, 0, 0, 0, 0]  # Score: 8 (Mild)
    gad7_test2 = [2, 2, 2, 2, 2, 2, 0]        # Score: 12 (Moderate)
    
    result2 = calculate_baseline_profile(phq9_test2, gad7_test2)
    print("Test 2 - Moderate Anxiety:")
    print(f"  PHQ-9: {result2['phq9_score']}/27 → {result2['phq9_level']}")
    print(f"  GAD-7: {result2['gad7_score']}/21 → {result2['gad7_level']}")
    print(f"  Baseline: {result2['overall_baseline_level']}")
    print(f"  Primary Issue: {result2['primary_issue']}\n")
    
    # Test case 3: Severe
    phq9_test3 = [3, 3, 3, 3, 3, 3, 3, 3, 3]  # Score: 27 (Severe)
    gad7_test3 = [3, 3, 3, 3, 3, 3, 3]        # Score: 21 (Severe)
    
    result3 = calculate_baseline_profile(phq9_test3, gad7_test3)
    print("Test 3 - Severe (Both):")
    print(f"  PHQ-9: {result3['phq9_score']}/27 → {result3['phq9_level']}")
    print(f"  GAD-7: {result3['gad7_score']}/21 → {result3['gad7_level']}")
    print(f"  Baseline: {result3['overall_baseline_level']}")
    print(f"  Risk Level: {result3['risk_level']}")
