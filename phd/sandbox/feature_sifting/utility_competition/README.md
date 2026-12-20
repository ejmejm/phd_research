```text
# Adaptive Feature Competition (AFC) with promotions

α_start = 0.05
μ = 0.02
d = 0.999
m_min = 0.5
r = 0.5
λ = 1
filter_noise = True

# Initialize the unit
n = number of inputs
α₀ = min(α_start, 1/n)
D = 1/α₀ - n
G = 0

Initialize input i:
    wᵢ = 0
    αᵢ = α₀
    Reset AutoStep traces for input i
    utilityᵢ = trendᵢ = maturityᵢ = ageᵢ = 0
    testedᵢ = False

Initialize each input

For each example (x, target):
    # 1. Learn the weights
    δ = target - sum(wᵢ xᵢ)
    Update weights and step sizes with AutoStep using δ, x and μ

    # 2. Update utility and protection
    For each input i:
        rateᵢ = effective step size after AutoStep normalization
        ageᵢ += 1
        ρ = (1 - d) / (1 - d^ageᵢ)
        old_utility = utilityᵢ
        utilityᵢ += ρ (|xᵢ wᵢ| - utilityᵢ)
        trendᵢ += rateᵢ (utilityᵢ - old_utility - trendᵢ)
        maturityᵢ += rateᵢ (1 - maturityᵢ)

    # 3. Identify replacements and promotions
    For each input i:
        eligibleᵢ = maturityᵢ ≥ m_min AND trendᵢ ≤ 0
        pruneᵢ = eligibleᵢ AND i is among the floor(r n) inputs with lowest utility
        promotedᵢ = eligibleᵢ AND NOT pruneᵢ AND NOT testedᵢ
        testedᵢ = testedᵢ OR eligibleᵢ

    # 4. Adapt the initial step size
    G += α₀ (δ² - G)
    D += λ × number of pruned inputs

    U = maximum utility
    P = maximum promoted utility, or 0
    threshold = α₀ G log(n + D) if filter_noise else 0

    if U² > threshold:
        D *= 1 - (P/U)²

    α₀ = 1 / (n + D)

    # 5. Replace unsuccessful inputs
    For each pruned input i:
        Generate a new input in slot i
        Initialize input i
```
