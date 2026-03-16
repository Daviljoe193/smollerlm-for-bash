#!/usr/bin/env bash
# ==============================================================================
# BASH-LLM V17-OPT: Fixed Point Rounding, Full Samplers, Pure Math, RAM Cached
# ==============================================================================

source bash_model/config.sh

echo "[Bash] Loading core weights..."

# [OPTIMIZED]: Faster array loading using direct read
load_array() {
    local -n _arr=$1
    local _line
    read -r _line < "$2"
    _line="${_line//$'\r'/}"
    _arr=($_line)
}

load_array w_norm_final bash_model/w_norm_final.txt
load_array rope_cos bash_model/rope_cos.txt
load_array rope_sin bash_model/rope_sin.txt
load_array tokens bash_model/prompt.txt

# [OPTIMIZED]: Load entire vocab into RAM instantly
mapfile -t vocab < "bash_model/vocab.txt"
for i in "${!vocab[@]}"; do vocab[i]="${vocab[i]//$'\r'/}"; done

for ((l=0; l<N_LAYERS; l++)); do
    load_array "w_rms_att_$l" "bash_model/w_rms_att_${l}.txt"
    load_array "w_rms_ffn_$l" "bash_model/w_rms_ffn_${l}.txt"
    load_array "w_q_$l" "bash_model/w_q_${l}.txt"
    load_array "w_k_$l" "bash_model/w_k_${l}.txt"
    load_array "w_v_$l" "bash_model/w_v_${l}.txt"
    load_array "w_o_$l" "bash_model/w_o_${l}.txt"
    load_array "w_w1_$l" "bash_model/w_w1_${l}.txt"
    load_array "w_w2_$l" "bash_model/w_w2_${l}.txt"
    load_array "w_w3_$l" "bash_model/w_w3_${l}.txt"
done

# [OPTIMIZED]: Load massive 2D matrices into RAM once, totally killing disk I/O per token
echo "[Bash] Caching LM Head (w_cls) into RAM..."
mapfile -t w_cls_lines < "bash_model/w_cls.txt"

echo "[Bash] Caching Embeddings (w_emb) into RAM..."
mapfile -t w_emb_lines < "bash_model/w_emb.txt"

declare -a kv_cache_k kv_cache_v x xb q k v att att_out hb hb2 cls_row head_acc
declare -a emb_cache
declare -A emb_cache_flags
declare -a recent_tokens _prev_recent_ids sample_logits

# --- PRECISION MATH KERNELS ---

# [OPTIMIZED]: Pure math contexts (( )) with no $ string coercions
isqrt() {
    (( $1 <= 0 )) && { __RES=0; return; }
    local rx=$1 ry=1
    while (( rx > ry )); do
        (( rx = (rx + ry) / 2 ))
        (( ry = $1 / rx ))
    done
    __RES=$rx
}

f_exp_neg() {
    local val=$1
    (( val < 0 )) && val=0
    (( val > 1048576 )) && { __RES=0; return; }
    
    local x_scaled int_part frac_part term1 term2 approx
    (( x_scaled = (val * 94548) >> 16 ))
    (( int_part = x_scaled >> 16 ))
    (( frac_part = x_scaled & 65535 ))
    
    (( term1 = (frac_part * 45426) >> 16 ))
    (( term2 = (((frac_part * frac_part) >> 16) * 15745) >> 16 ))
    (( approx = 65536 - term1 + term2 ))
    
    (( __RES = approx >> int_part ))
}

silu_q16() {
    local val=$1
    if (( val >= 0 )); then
        f_exp_neg "$val"
        (( __RES = (val * (4294967296 / (65536 + __RES)) + 32768) >> 16 ))
    else
        local abs_val
        (( abs_val = -val ))
        f_exp_neg "$abs_val"
        local e_neg=$__RES
        (( __RES = (val * e_neg) / (65536 + e_neg) ))
    fi
}

rms_norm_x_to_xb() {
    local -n w_arr_ref=$1
    local r_size=$2
    local ss=0 i_r s inv_s tmp mean
    
    for ((i_r=0; i_r<r_size; i_r++)); do
        (( ss += x[i_r] * x[i_r] ))
    done
    
    (( mean = ss / r_size + EPS_Q32 ))
    isqrt "$mean"; s=$__RES
    (( s == 0 )) && s=1
    
    (( inv_s = 4294967296 / s ))
    
    for ((i_r=0; i_r<r_size; i_r++)); do
        (( tmp = (x[i_r] * inv_s + 32768) >> 16 ))
        (( xb[i_r] = (tmp * w_arr_ref[i_r] + 32768) >> 16 ))
    done
}

matmul() {
    local -n in_arr_ref=$1
    local -n w_arr_ref=$2
    local -n out_arr_ref=$3
    local n=$4 d=$5
    local i j val w_idx=0
    
    local rem d_unroll
    (( rem = d % 8 ))
    (( d_unroll = d - rem ))
    
    for ((i=0; i<n; i++)); do
        (( val = 0 ))
        for ((j=0; j<d_unroll; j+=8)); do
            (( val += in_arr_ref[j]   * w_arr_ref[w_idx]
                    + in_arr_ref[j+1] * w_arr_ref[w_idx+1]
                    + in_arr_ref[j+2] * w_arr_ref[w_idx+2]
                    + in_arr_ref[j+3] * w_arr_ref[w_idx+3]
                    + in_arr_ref[j+4] * w_arr_ref[w_idx+4]
                    + in_arr_ref[j+5] * w_arr_ref[w_idx+5]
                    + in_arr_ref[j+6] * w_arr_ref[w_idx+6]
                    + in_arr_ref[j+7] * w_arr_ref[w_idx+7] ))
            (( w_idx += 8 ))
        done
        for ((j=d_unroll; j<d; j++)); do
            (( val += in_arr_ref[j] * w_arr_ref[w_idx++] ))
        done
        (( out_arr_ref[i] = (val + 32768) >> 16 ))
    done
}

# --- SAMPLING MATH KERNELS ---

# PRNG (xorshift64)
if [[ "${SEED:-}" =~ ^-?[0-9]+$ ]]; then
    (( RAND_STATE = SEED ))
else
    (( RAND_STATE = $(printf '%(%s)T' -1) ^ $$ ))
fi
# [CRITICAL]: xorshift64 permanently breaks if the seed is exactly 0. 
(( RAND_STATE == 0 )) && (( RAND_STATE = 1 ))

rng_next() {
    (( RAND_STATE ^= (RAND_STATE << 13) ))
    (( RAND_STATE ^= (RAND_STATE >> 7) ))
    (( RAND_STATE ^= (RAND_STATE << 17) ))
    (( __RNG = RAND_STATE & 0x7FFFFFFFFFFFFFFF ))
}

sample_token() {
    local n_candidates=$VOCAB_SIZE
    local temp=${TEMPERATURE:-52428} 
    local k=${TOP_K:-40}
    local top_p=${TOP_P:-58982}      
    local min_p_thresh=${MIN_P:-6553}
    
    local -a top_val top_idx probs
    local count=0 i j min_in_top=-4611686018427387904 min_pos=0 sum_exp=0 lv scaled abs_s max_l

    # 1. Top-K Sorting Phase
    for ((i=0; i<n_candidates; i++)); do
        lv=${sample_logits[i]}
        if (( count < k )); then
            top_val[count]=$lv
            top_idx[count]=$i
            if (( count == 0 || lv < min_in_top )); then
                min_in_top=$lv; min_pos=$count
            fi
            (( count++ ))
            if (( count == k )); then
                min_in_top=${top_val[0]}; min_pos=0
                for ((j=1; j<k; j++)); do
                    if (( top_val[j] < min_in_top )); then
                        min_in_top=${top_val[j]}; min_pos=$j
                    fi
                done
            fi
        elif (( lv > min_in_top )); then
            top_val[min_pos]=$lv
            top_idx[min_pos]=$i
            min_in_top=${top_val[0]}; min_pos=0
            for ((j=1; j<k; j++)); do
                if (( top_val[j] < min_in_top )); then
                    min_in_top=${top_val[j]}; min_pos=$j
                fi
            done
        fi
    done

    # Sort the Top-K array descending
    for ((i=1; i<count; i++)); do
        local tv=${top_val[i]} ti=${top_idx[i]}
        j=$i
        while (( j > 0 && top_val[j-1] < tv )); do
            top_val[j]=${top_val[j-1]}
            top_idx[j]=${top_idx[j-1]}
            (( j-- ))
        done
        top_val[j]=$tv
        top_idx[j]=$ti
    done

    # 2. Temperature & Softmax
    max_l=${top_val[0]}
    for ((i=0; i<count; i++)); do
        (( scaled = ((top_val[i] - max_l) << 16) / temp ))
        if (( scaled < -1048576 )); then
            probs[i]=0
        else
            (( abs_s = -scaled ))
            f_exp_neg "$abs_s"
            probs[i]=$__RES
        fi
        (( sum_exp += probs[i] ))
    done
    if (( sum_exp == 0 )); then __SAMPLED=${top_idx[0]}; return; fi

    # Normalize softmax array
    for ((i=0; i<count; i++)); do (( probs[i] = (probs[i] << 16) / sum_exp )); done

    # 3. Min-P Truncation
    local max_prob=${probs[0]} threshold effective_k=$count
    (( threshold = (max_prob * min_p_thresh) >> 16 ))
    for ((i=0; i<count; i++)); do
        if (( probs[i] < threshold )); then
            effective_k=$i
            break
        fi
    done
    (( effective_k == 0 )) && effective_k=1

    # 4. Top-P (Nucleus) Truncation
    local cdf=0
    for ((i=0; i<effective_k; i++)); do
        (( cdf += probs[i] ))
        if (( cdf > top_p && i > 0 )); then
            effective_k=$((i+1))
            break
        fi
    done

    # Re-normalize over final filtered set
    sum_exp=0
    for ((i=0; i<effective_k; i++)); do (( sum_exp += probs[i] )); done

    # 5. Gumbel / Coin flip Sample
    rng_next
    local coin
    (( coin = __RNG % sum_exp ))
    cdf=0
    for ((i=0; i<effective_k; i++)); do
        (( cdf += probs[i] ))
        if (( coin < cdf )); then
            __SAMPLED=${top_idx[i]}
            return
        fi
    done
    __SAMPLED=${top_idx[effective_k - 1]}
}

decode_hex() {
    local hex=$1
    local i_hx
    for ((i_hx=0; i_hx<${#hex}; i_hx+=2)); do
        printf "\\x${hex:$i_hx:2}"
    done
}

get_emb() {
    local target_token=$1
    local i cache_off _line
    
    if [[ ${emb_cache_flags[$target_token]} == "1" ]]; then
        (( cache_off = target_token * DIM ))
        for ((i=0; i<DIM; i++)); do (( x[i] = emb_cache[cache_off + i] )); done
        return
    fi
    
    # [OPTIMIZED]: Fetch string row from RAM, not disk
    _line="${w_emb_lines[$target_token]}"
    _line="${_line//$'\r'/}"
    local -a emb_row=($_line)
    
    (( cache_off = target_token * DIM ))
    for ((i=0; i<DIM; i++)); do 
        (( x[i] = emb_row[i] ))
        (( emb_cache[cache_off + i] = emb_row[i] ))
    done
    emb_cache_flags[$target_token]="1"
}

# --- GENERATION LOOP ---

echo -n "[Bash] Processing Prompt: "
for t in "${tokens[@]}"; do
    if (( t > 2 )); then decode_hex "${vocab[$t]}"; fi
done
echo -e "\n\n[Bash] Generating Output...\n"

(( pos = 0 ))
while (( pos < MAX_SEQ )); do
    current_token=${tokens[pos]}

    for _id in "${_prev_recent_ids[@]}"; do recent_tokens[$_id]=0; done
    _prev_recent_ids=()
    
    (( start_ctx = pos - 64 ))
    (( start_ctx < 0 )) && start_ctx=0
    for ((i=start_ctx; i<=pos; i++)); do
        recent_tokens[${tokens[i]}]=1
        _prev_recent_ids+=(${tokens[i]})
    done

    get_emb "$current_token"

    for ((l=0; l<N_LAYERS; l++)); do
        rms_norm_x_to_xb "w_rms_att_$l" "$DIM"
        
        matmul xb "w_q_$l" q "$ATTN_DIM" "$DIM"
        matmul xb "w_k_$l" k "$KV_DIM" "$DIM"
        matmul xb "w_v_$l" v "$KV_DIM" "$DIM"
        
        (( half = HEAD_SIZE / 2 ))
        for ((h_idx=0; h_idx<N_HEADS; h_idx++)); do
            (( head_off = h_idx * HEAD_SIZE ))
            for ((j=0; j<HEAD_SIZE; j+=2)); do
                (( r_idx = pos * half + (j / 2) ))
                (( rc = rope_cos[r_idx], rs = rope_sin[r_idx] ))

                (( idx1 = head_off + j, idx2 = head_off + j + 1 ))

                # [OPTIMIZED]: No more string fallback coercions
                (( q0 = q[idx1], q1 = q[idx2] ))
                (( q[idx1] = (q0 * rc - q1 * rs + 32768) >> 16 ))
                (( q[idx2] = (q1 * rc + q0 * rs + 32768) >> 16 ))
                
                if (( h_idx < N_KV_HEADS )); then
                    (( kv_head_off = h_idx * HEAD_SIZE ))
                    (( k_idx1 = kv_head_off + j, k_idx2 = kv_head_off + j + 1 ))
                    
                    (( k0 = k[k_idx1], k1 = k[k_idx2] ))
                    (( k[k_idx1] = (k0 * rc - k1 * rs + 32768) >> 16 ))
                    (( k[k_idx2] = (k1 * rc + k0 * rs + 32768) >> 16 ))
                fi
            done
        done
        
        (( kv_off = l * MAX_SEQ * KV_DIM + pos * KV_DIM ))
        
        for ((i=0; i<KV_DIM; i++)); do
            (( kv_cache_k[kv_off + i] = k[i] ))
            (( kv_cache_v[kv_off + i] = v[i] ))
        done

        (( heads_per_kv = N_HEADS / N_KV_HEADS ))
        (( hs_rem = HEAD_SIZE % 8, hs_unroll = HEAD_SIZE - hs_rem ))
        
        for ((h_idx=0; h_idx<N_HEADS; h_idx++)); do
            (( head_off = h_idx * HEAD_SIZE ))
            (( kv_h_idx = h_idx / heads_per_kv ))
            (( kv_head_off = kv_h_idx * HEAD_SIZE ))
            
            max_score=-4611686018427387904
            
            for ((t_step=0; t_step<=pos; t_step++)); do
                (( score = 0 ))
                (( k_off = l * MAX_SEQ * KV_DIM + t_step * KV_DIM + kv_head_off ))
                for ((i=0; i<hs_unroll; i+=8)); do
                    (( score += q[head_off+i]   * kv_cache_k[k_off+i]
                              + q[head_off+i+1] * kv_cache_k[k_off+i+1]
                              + q[head_off+i+2] * kv_cache_k[k_off+i+2]
                              + q[head_off+i+3] * kv_cache_k[k_off+i+3]
                              + q[head_off+i+4] * kv_cache_k[k_off+i+4]
                              + q[head_off+i+5] * kv_cache_k[k_off+i+5]
                              + q[head_off+i+6] * kv_cache_k[k_off+i+6]
                              + q[head_off+i+7] * kv_cache_k[k_off+i+7] ))
                done
                for ((i=hs_unroll; i<HEAD_SIZE; i++)); do
                    (( score += q[head_off+i] * kv_cache_k[k_off+i] ))
                done
                
                # [OPTIMIZED]: Grouped arithmetic
                (( score = ( (((score + 32768) >> 16) * ATTN_SCALER) + 32768) >> 16 ))
                
                att[t_step]=$score
                (( score > max_score )) && max_score=$score
            done
            
            (( sum_exp = 0 ))
            for ((t_step=0; t_step<=pos; t_step++)); do
                f_exp_neg $(( max_score - att[t_step] ))
                att[t_step]=$__RES
                (( sum_exp += __RES ))
            done
            (( sum_exp == 0 )) && sum_exp=1
            
            for ((i=0; i<HEAD_SIZE; i++)); do head_acc[i]=0; done
            
            for ((t_step=0; t_step<=pos; t_step++)); do
                (( norm_att = (att[t_step] << 16) / sum_exp ))
                (( v_off = l * MAX_SEQ * KV_DIM + t_step * KV_DIM + kv_head_off ))
                for ((i=0; i<HEAD_SIZE; i++)); do
                    (( head_acc[i] += norm_att * kv_cache_v[v_off+i] ))
                done
            done
            
            for ((i=0; i<HEAD_SIZE; i++)); do
                (( att_out[head_off+i] = (head_acc[i] + 32768) >> 16 ))
            done
        done
        
        matmul att_out "w_o_$l" xb "$DIM" "$ATTN_DIM"
        for ((i=0; i<DIM; i++)); do (( x[i] += xb[i] )); done
        
        rms_norm_x_to_xb "w_rms_ffn_$l" "$DIM"
        
        matmul xb "w_w1_$l" hb "$HIDDEN_DIM" "$DIM"
        matmul xb "w_w3_$l" hb2 "$HIDDEN_DIM" "$DIM"
        
        for ((i=0; i<HIDDEN_DIM; i++)); do
            silu_q16 "${hb[i]}"
            (( hb[i] = (__RES * hb2[i] + 32768) >> 16 ))
        done
        
        matmul hb "w_w2_$l" xb "$DIM" "$HIDDEN_DIM"
        
        for ((i=0; i<DIM; i++)); do (( x[i] += xb[i] )); done
    done
    
    # Generate Output via Logits
    if (( pos >= ${#tokens[@]} - 1 )); then
        rms_norm_x_to_xb w_norm_final "$DIM"
        
        i_tok=0
        rep_pen=78643 # 1.2 Penalty Fixed Point (1.2 * 65536)
        
        (( cls_rem = DIM % 8 ))
        (( cls_unroll = DIM - cls_rem ))
        
        # [OPTIMIZED]: Iterate through RAM-cached lines instead of slow disk I/O
        for line in "${w_cls_lines[@]}"; do
            line="${line//$'\r'/}"
            cls_row=($line)
            (( val = 0 ))
            
            for ((j=0; j<cls_unroll; j+=8)); do
                (( val += xb[j]   * cls_row[j]
                        + xb[j+1] * cls_row[j+1]
                        + xb[j+2] * cls_row[j+2]
                        + xb[j+3] * cls_row[j+3]
                        + xb[j+4] * cls_row[j+4]
                        + xb[j+5] * cls_row[j+5]
                        + xb[j+6] * cls_row[j+6]
                        + xb[j+7] * cls_row[j+7] ))
            done
            for ((j=cls_unroll; j<DIM; j++)); do
                (( val += xb[j] * cls_row[j] ))
            done
            
            (( val = (val + 32768) >> 16 ))

            # Repetition Penalty inside pure math context
            if [[ ${recent_tokens[i_tok]} == "1" ]] && (( i_tok > 16 )); then
                if (( val > 0 )); then
                    (( val = (val << 16) / rep_pen ))
                else
                    (( val = (val * rep_pen + 32768) >> 16 ))
                fi
            fi
            
            sample_logits[i_tok]=$val
            (( i_tok++ ))
        done 
        
        # Hyperparameters Set
        TEMPERATURE=52428  
        TOP_P=58982        
        TOP_K=40
        MIN_P=6553         
        
        sample_token
        best_token=$__SAMPLED
        
        tokens[$((pos+1))]=$best_token
        decode_hex "${vocab[$best_token]}"
        
        if (( best_token == 2 || best_token == 0 )); then
            echo -e "\n\n[Bash] Finished Generation."
            break
        fi
    fi
    
    (( pos++ ))
done
