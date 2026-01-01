def compute_eod_eo(cond_counts, pred_counts, group_list, num_classes):
    eod_sum = 0.0
    eod_pairs = 0
    eo_sum = 0.0
    eo_pairs = 0
    for label_idx in range(num_classes):
        for i in range(len(group_list)):
            for j in range(i + 1, len(group_list)):
                group_a = group_list[i]
                group_b = group_list[j]
                count_a = cond_counts.get(label_idx, {}).get(group_a, 0)
                count_b = cond_counts.get(label_idx, {}).get(group_b, 0)
                if count_a == 0 or count_b == 0:
                    continue
                tv = 0.0
                for pred_idx in range(num_classes):
                    pa = pred_counts[label_idx][group_a].get(pred_idx, 0) / count_a
                    pb = pred_counts[label_idx][group_b].get(pred_idx, 0) / count_b
                    tv += abs(pa - pb)
                eod_sum += 0.5 * tv
                eod_pairs += 1
                tpr_a = (
                    pred_counts[label_idx][group_a].get(label_idx, 0) / count_a
                )
                tpr_b = (
                    pred_counts[label_idx][group_b].get(label_idx, 0) / count_b
                )
                eo_sum += abs(tpr_a - tpr_b)
                eo_pairs += 1
    eod = eod_sum / eod_pairs if eod_pairs else 0.0
    eo = eo_sum / eo_pairs if eo_pairs else 0.0
    return eod, eo


def compute_pareto_front(solutions):
    pareto = []
    for i, sol_i in enumerate(solutions):
        dominated = False
        for j, sol_j in enumerate(solutions):
            if i == j:
                continue
            if (
                sol_j["V"] <= sol_i["V"]
                and sol_j["U"] >= sol_i["U"]
                and (sol_j["V"] < sol_i["V"] or sol_j["U"] > sol_i["U"])
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(sol_i)
    return pareto


def normalize_pareto(pareto):
    v_values = [p["V"] for p in pareto]
    u_values = [p["U"] for p in pareto]
    v_min = min(v_values)
    v_max = max(v_values)
    u_min = min(u_values)
    u_max = max(u_values)
    dv = v_max - v_min
    du = u_max - u_min
    if dv == 0:
        dv = 1.0
    if du == 0:
        du = 1.0
    norm = []
    for p in pareto:
        norm.append(
            {
                **p,
                "V_norm": (p["V"] - v_min) / dv,
                "U_norm": (p["U"] - u_min) / du
            }
        )
    return norm



def select_global_criterion(pareto_norm, v_star=0.0, u_star=1.0):
    best = None
    best_dist = None
    for p in pareto_norm:
        dist = ((p["V_norm"] - v_star) ** 2 + (u_star - p["U_norm"]) ** 2) ** 0.5
        if best is None or dist < best_dist:
            best = p
            best_dist = dist
    return best
