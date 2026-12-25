# Research Guide (Roman Urdu)

Ye file aap ke research ka **naqsha** hai: ab tak kya mila, kya abhi khula hai, aur paper kaise likhna hai.
Saare numbers `results/` ki CSV files se hain. Script dobara chalao to wahi numbers aayenge.

---

## 1. Research sawal

> **Kya ek chhota sa seekha hua "referee" model, jo sirf gradients ka angle (cos θ), unka size ka
> farq aur losses ki progress dekhta hai, gradient conflict ko MGDA/PCGrad jaise math tareeqon se
> behtar suljha sakta hai, aur kya wo naye problems pe bhi chalta hai?**

Iske neeche teen chhote sawal:
1. Conflict kab **asli trade-off** hai aur kab sirf **raaste ka jhagra**?
2. Har math tareeqa (sum, normalized, PCGrad, MGDA) kis surat mein jeetta ya haarta hai, aur **kyun**?
3. Referee ko "ungli pakar ke" (MGDA ki naqal) aur phir RL se sikhana: kya ye ustaad se aage nikalta hai?

---

## 2. Ab tak ke findings (asli experiments se)

### Finding 1: Imbalance mein na sum neutral hai, na MGDA (exp1)
`toy-imbalanced` mein L2, L1 se 10 guna louder hai:
- **sum** aakhir mein **L2 (louder) ke minimum** ke paas pohanchta hai: L1 = 1.65, L2 = 0.17
- **MGDA** ulta **L1 (quieter) ke minimum** ke paas pohanchta hai: L1 = 0.02, L2 = 15.8

**Wajah (math):** MGDA *minimum-norm* combination dhoondta hai, is liye chhote gradient wale task
ki taraf jhukta hai. Sum mein bara gradient jeetta hai.
Figure: `results/exp1_trajectories.png`

### Finding 2: Balanced tasks mein saare tareeqe barabar hain (exp2)
Shared-trunk network, scales 1/1: sum, PCGrad aur normalized ka log-improvement ≈ **5.6–5.7**, yaani farq
noise ke andar hai. Ye **Kurin et al. 2022** aur **Xin et al. 2022** ki baat se milta hai ke simple sum
ek bohot mazboot baseline hai.
Scales 1/10 (imbalance) pe farq aata hai (ye numbers sirf rho=0 ke hain): **normalized 5.87**, PCGrad 5.14, sum 4.63, **MGDA 3.37**.
rho=+0.9 aur −0.9 pe PCGrad ka mean normalized se thoda zyada hai (5.68 vs 5.58, 5.64 vs 5.53), lekin ye farq noise ke andar hai.
MGDA ne louder task ko bilkul chhor diya (test loss 2 ≈ 34).

⚠️ `rho` (task relatedness) se conflict rate zyada nahi badla, kyunke har setting mein ≈ 0.9 raha. **Ye knob
conflict ko control nahi karta.** Ise behtar banana khud ek chhota research kaam hai.

### Finding 3: PINN pe MGDA bilkul fail, sum unstable (exp3)
| method | k=2 error | k=4 error |
|---|---|---|
| mgda | 0.998 ❌ | 1.000 ❌ |
| sum | 7.8e-4 | 0.275 ± 0.36 ⚠️ |
| pcgrad | 1.0e-4 | 1.3e-2 |
| normalized | 1.3e-4 | 2.1e-3 |
| weighted(0.25, 0.75) | 5.5e-4 | 2.0e-3 |

### Finding 4: MGDA kyun fail hua? (hypothesis, aur uska test)
**Dekha:** MGDA ka α (physics loss ka weight) **94% steps pe bilkul 0** tha. MGDA ne physics loss
ko poori tarah nazarandaz kar diya, kyunke boundary ka gradient chhota tha.

**Test:** α ko [0.01, 0.99] mein rakho (`mgda-clip(0.01)`):
| | k=2 | k=4 |
|---|---|---|
| mgda | 0.998 | 1.000 |
| **mgda-clip(0.01)** | **7.0e-5** | **2.3e-4** |
| weighted(0.01, 0.99) *(control)* | 1.1e-3 ± 1.4e-3 | 3.1e-4 |

**Imaandar nateeja:** clip lagane se MGDA sab se behtar ban gaya. Lekin control (fixed 1%/99%
weight) bhi k=4 pe qareeb qareeb utna hi achha hai. Matlab zyada tar fayda **"boundary ko bohot
zyada weight do, lekin physics ko zero mat karo"** se aata hai. MGDA ka *adaptive* hissa sirf k=2
pe thoda faida deta dikhta hai, aur wahan variance zyada hai. **Ye pakka karne ke liye zyada seeds aur
zyada PDEs chahiye.**

### Finding 5: Referee (exp4)
**Phase 1, imitation:** referee ne MGDA ko bohot achhi tarah copy kiya (|α − α_MGDA| ≈ 0.0007). Lekin
`train_imitation` labels ko [0.01, 0.99] mein clamp karta hai, is liye ye asal mein **"clipped MGDA"** ban gaya, aur PINN pe
**sab se achha** chala (k=2: 6.2e-5, k=4: 2.1e-4). Ye Finding 4 se bilkul milta hai.

**Phase 2, RL:** random quadratics pe MGDA se kaafi aage nikla:
| unseen quadratics | mgda | imitation | **RL referee** | sum | normalized |
|---|---|---|---|---|---|
| aligned (raaste ka conflict) | 3.90 | 4.26 | **8.23** | 8.16 | 9.27 |
| trade-off (asli) | 2.86 | 2.99 | **3.10** | 3.09 | 3.11 |

Yaani RL ne MGDA ko peeche chhora aur **sum/PCGrad ke barabar** aaya, lekin **normalized ko nahi haraya**.
`results/exp4_alpha_maps.png` dikhati hai ke RL ne MGDA se bilkul **alag policy** seekhi.

**Out-of-distribution (sab se zaroori sabaq):** PINN k=4 pe RL referee **fail** hua (error 1.36).
Wo sirf quadratics pe train hua tha aur un pe "overfit" ho gaya. Safety check ne madad nahi ki (3.24),
kyunke wo **MGDA pe wapas** jata hai, aur PINN pe MGDA khud kharab hai.

---

## 3. Khule sawal (aap ka asli research yahan hai)

1. **Training distribution:** referee ko sirf quadratics ke bajaye mixed problems pe sikhao (quadratics +
   chhote networks + chhote PINNs). Kya OOD generalization behtar hoti hai?
2. **Behtar safety fallback:** MGDA ke bajaye `mgda-clip` ya PCGrad pe wapas jao. Kya safety check
   phir faida deta hai?
3. **Teacher ka chunaav:** MGDA ke bajaye `mgda-clip` ya normalized ki naqal karo, phir RL. Kya
   behtar shuruaat behtar nateeja deti hai? (AlphaGo vs AlphaZero wala sawal!)
4. **Clipped MGDA ka asli faida:** kya adaptive α fixed heavy weight se behtar hai? Is ke liye 10+ seeds,
   aur heat/Burgers equation jaise doosre PDEs pe test karo.
5. **Path conflict vs trade-off ki pehchaan:** kya training ke dauran cos θ aur loss ke pattern se pata
   chal sakta hai ke conflict asli trade-off hai ya nahi? (`toy-aligned` vs `toy-symmetric` ka data
   pehle se log ho raha hai.)
6. **RL ki bajaye meta-gradient:** referee ko training ke andar se gradient guzaar ke sikhao (Hessian
   aayega). Kya ye RL se tez ya behtar hai?
7. **Reward design:** abhi reward = mean log-improvement hai. Worst-task reward lagao to kya hota hai?

**Mera mashwara:** pehle **sawal 1 + 2** karo. Ye seedhe Finding 5 ki kamzori theek karte hain, aur agar
referee PINN pe `mgda-clip` jitna ya behtar ho gaya to ye ek achha workshop paper ka result hai.

---

## 4. Paper ka khaka

**Title (misaal):** *"When Does a Learned Referee Beat MGDA? Gradient Conflict, Saturation, and
Generalization in Multi-Objective Training"*

1. **Introduction:** gradient conflict kya hai, aur PCGrad/MGDA kyun bane
2. **Background:** cos θ, Taylor expansion (ΔL ≈ −η g·d), PCGrad, MGDA, Pareto stationarity
3. **Method:** referee features, MGDA formula `(1 − rc)/(r² + 1 − 2rc)` (referee MGDA ko represent kar sakta
   hai), imitation → RL, safety check
4. **Experiments:** toys (Finding 1), multi-task (Finding 2), PINN (Findings 3–4), referee (Finding 5)
5. **Analysis:** α maps, MGDA saturation, OOD failure
6. **Limitations:** chhote problems, kam seeds, sirf 2 tasks
7. **Conclusion**

⚠️ **Imaandari ke usool:**
- Har table mein **seeds aur ± std** do
- **Sum aur tuned weights** ko hamesha baseline rakho (Kurin/Xin ki warning)
- Jo kaam nahi kiya (RL ka OOD fail) wo bhi likho. Reviewers isay pasand karte hain.

---

## 5. Code kaise chalana hai

```bash
pip install -r requirements.txt
python demo.py                                 # 15 second ka demo
python -m pytest -q tests                      # math check
python experiments/exp1_toys.py                # ~10 s
python experiments/exp2_multitask.py           # ~2 min
python experiments/exp3_pinn.py                # ~7 min
python experiments/exp4_referee.py             # ~5 min (referee train + eval)
python experiments/exp4_referee.py --skip-train   # sirf evaluation, saved referee se
```

Naya aggregator banana ho to `conflictlab/aggregators.py` mein `Aggregator` class se banao:
`__call__(G, ctx)` → `(d, info)`. G ki har row ek task ka gradient hai, aur d wo direction hai jis mein neeche jana hai.
