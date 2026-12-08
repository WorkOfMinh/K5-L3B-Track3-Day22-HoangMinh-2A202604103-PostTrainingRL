"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import re

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")

    # Token hóa, giữ vị trí để kiểm tra dấu âm liền trước literal.
    tokens = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        match = re.match(r"[0-9]+|[+*()\-]", expr[pos:])
        if match is None:
            raise ValueError("Biểu thức chứa ký tự không hợp lệ")
        token = match.group()
        tokens.append((token, pos))
        pos += len(token)

    index = 0

    def peek():
        return tokens[index][0] if index < len(tokens) else None

    def take():
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Thiếu toán hạng")
        item = tokens[index]
        index += 1
        return item

    def canonical(left, op, right):
        if op in ("+", "*"):
            left, right = sorted((left, right))
        return f"({left}{op}{right})"

    def atom():
        token, start = take()
        if token == "(":
            value = additive()
            if take()[0] != ")":
                raise ValueError("Thiếu dấu ngoặc đóng")
            return value
        if token == "-":
            number, number_start = take()
            if not number.isdigit() or number_start != start + 1:
                raise ValueError("Dấu âm phải liền trước số nguyên")
            return str(-int(number))
        if token.isdigit():
            return str(int(token))
        raise ValueError("Toán hạng không hợp lệ")

    def multiplicative():
        left = atom()
        while peek() == "*":
            take()
            left = canonical(left, "*", atom())
        return left

    def additive():
        left = multiplicative()
        while peek() in ("+", "-"):
            op, _ = take()
            left = canonical(left, op, multiplicative())
        return left

    result = additive()
    if index != len(tokens):
        raise ValueError("Biểu thức còn token thừa")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or any(
        not isinstance(family, str) or not family for family in heldout_families
    ):
        raise ValueError("heldout_families không hợp lệ")

    splits = {"train_pool": [], "dev": [], "heldout": []}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    validated = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        task_id, family = row.get("id"), row.get("family")
        expr, prompt, split = row.get("expr"), row.get("prompt"), row.get("split")
        if (
            not isinstance(task_id, str) or not task_id
            or not isinstance(family, str) or not family
            or not isinstance(expr, str)
            or not isinstance(prompt, list)
            or any(
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)
                for message in prompt
            )
            or not isinstance(split, str) or split not in priority
            or (family not in heldout_families and split == "heldout")
        ):
            raise ValueError("Dòng dữ liệu không hợp lệ")
        target = "heldout" if family in heldout_families else split
        try:
            fingerprint = expr_fingerprint(expr)
            digest = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng dữ liệu không hợp lệ") from error

        validated.append((task_id, priority[split], canonical_row, target,
                          digest, fingerprint, row))

    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, target, digest, fingerprint, row in sorted(
        validated, key=lambda item: item[:3]
    ):
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        splits[target].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (
        type(n) is not int or n < 0
        or type(lo) is not int or type(hi) is not int
        or not 0 <= lo <= hi <= 8
        or type(per_family) is not bool
    ):
        raise ValueError("Tham số chọn ID không hợp lệ")

    by_id = _validate_passrates(passrates)
    eligible = sorted(
        (row for row in by_id.values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError("Không đủ ID hợp lệ")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    groups = defaultdict(deque)
    for row in eligible:
        groups[row["family"]].append(row["id"])
    selected = []
    families = sorted(groups)
    while len(selected) < n:
        for family in families:
            if groups[family]:
                selected.append(groups[family].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _validate_passrates(passrates)
    zero_std_prob(0.0, G)  # Validate G, kể cả khi ids rỗng.
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    seen = set()
    probabilities = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in by_id or task_id in seen:
            raise ValueError("ID thiếu, trùng hoặc không hợp lệ")
        seen.add(task_id)
        probabilities.append(zero_std_prob(by_id[task_id]["c"] / 8, G))
    return sum(probabilities) / len(probabilities) if probabilities else 0.0


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    """Validate chung các dòng calibration và lập chỉ mục theo ID."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi passrate phải là dict")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if (
            not isinstance(task_id, str) or not task_id or task_id in by_id
            or not isinstance(family, str) or not family
            or type(c) is not int or not 0 <= c <= 8
            or ("n" in row and (type(row["n"]) is not int or row["n"] != 8))
        ):
            raise ValueError("Dòng passrate không hợp lệ")
        by_id[task_id] = row
    return by_id
