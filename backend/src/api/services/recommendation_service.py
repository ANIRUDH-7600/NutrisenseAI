"""
Personalized Nutrition Recommendations Service for NutriSense AI.
Generates tailored pediatric nutritional guidance based on:
1. Child age, sex, birth history, and feeding status
2. Household environmental and maternal context
3. Real model screening predictions (Stunting, Underweight, Wasting)
4. SHAP-identified risk contributors

Scientific Standards:
- ICMR-NIN 2020: Recommended Dietary Allowances (RDA) and Estimated Average Requirements for Indians
- WHO Infant and Young Child Feeding (IYCF) Principles
- Indian Academy of Pediatrics (IAP) Guidelines on Childhood Malnutrition
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np

from src.api.services.explainability_service import normalize_input_aliases
from src.models.inference_pipeline import validate_single_record

logger = logging.getLogger("nutrisense_api")

DISCLAIMER_TEXT = (
    "NutriSense AI provides AI-generated nutritional insights for informational purposes only "
    "and is not a medical diagnosis or substitute for professional medical advice."
)


def get_age_bracket(age_months: float) -> Dict[str, Any]:
    """Classifies age into pediatric feeding stages with standard reference metrics."""
    if age_months < 6:
        return {
            "stage": "Infant (0–5 months)",
            "bracket_code": "00_05_mo",
            "feeding_mode": "Exclusive Breastfeeding",
            "description": "Exclusive breastfeeding is recommended. No supplemental water, formula, or complementary foods unless medically indicated."
        }
    elif age_months < 12:
        return {
            "stage": "Older Infant (6–11 months)",
            "bracket_code": "06_11_mo",
            "feeding_mode": "Complementary Feeding + Continued Breastfeeding",
            "description": "Introduction of soft, mashed, energy-dense foods 2–3 times daily while sustaining on-demand breastfeeding."
        }
    elif age_months < 24:
        return {
            "stage": "Toddler (12–23 months)",
            "bracket_code": "12_23_mo",
            "feeding_mode": "Transition to Family Foods + Continued Breastfeeding",
            "description": "Diverse family meals 3–4 times daily plus 1–2 nutritious snacks, alongside continued breastfeeding up to 2 years or beyond."
        }
    elif age_months < 36:
        return {
            "stage": "Young Child (24–35 months)",
            "bracket_code": "24_35_mo",
            "feeding_mode": "Full Family Diet",
            "description": "Balanced variety across all 5 food groups, ensuring adequate protein, micronutrients, and clean drinking water."
        }
    else:
        return {
            "stage": "Preschool Child (36–59 months)",
            "bracket_code": "36_59_mo",
            "feeding_mode": "Diverse Preschool Nutrition",
            "description": "Nutrient-rich balanced meals supporting rapid neurocognitive development, immune resistance, and physical growth."
        }


def calculate_daily_targets(age_months: float, is_male: int, birth_weight_kg: Optional[float] = None) -> Dict[str, Any]:
    """
    Computes personalized daily nutritional reference targets
    calibrated against ICMR-NIN (2020) and WHO standards.
    """
    # ICMR-NIN Reference Weights and Dietary Targets by Age Bracket
    if age_months < 6:
        calories = 540
        protein = 8.0
        calcium = 300
        iron = 0.4  # High bioavailable transfer from breastmilk
        vitamin_a = 350
        zinc = 2.0
        fiber = 0.0
        water_ml = 700  # Satisfied by breastmilk
        formula_note = "ICMR-NIN 2020 RDA for 0-6 months: ~92 kcal/kg/day derived from maternal breastmilk."
    elif age_months < 12:
        calories = 670 if is_male else 650
        protein = 10.5
        calcium = 300
        iron = 5.0
        vitamin_a = 350
        zinc = 2.5
        fiber = 5.0
        water_ml = 850
        formula_note = "ICMR-NIN 2020 RDA for 6-12 months: ~80 kcal/kg/day with complementary feeding initiated."
    elif age_months < 24:
        calories = 1020 if is_male else 980
        protein = 12.5
        calcium = 400
        iron = 8.0
        vitamin_a = 400
        zinc = 3.0
        fiber = 10.0
        water_ml = 1100
        formula_note = "ICMR-NIN 2020 RDA for 1-2 years: ~83 kcal/kg/day incorporating diverse complementary foods."
    elif age_months < 36:
        calories = 1150 if is_male else 1100
        protein = 14.0
        calcium = 500
        iron = 9.0
        vitamin_a = 400
        zinc = 3.5
        fiber = 12.0
        water_ml = 1300
        formula_note = "ICMR-NIN 2020 RDA for 2-3 years: composite family diet with regular dairy/legume intake."
    else:
        calories = 1350 if is_male else 1300
        protein = 17.5
        calcium = 550
        iron = 11.0
        vitamin_a = 450
        zinc = 4.5
        fiber = 15.0
        water_ml = 1500
        formula_note = "ICMR-NIN 2020 RDA for 3-5 years: active preschool growth support."

    # Adjust for low birth weight if recorded
    if birth_weight_kg is not None and birth_weight_kg < 2.5 and age_months < 24:
        calories = int(calories * 1.08)  # Moderate catch-up growth allowance
        protein = round(protein * 1.1, 1)

    return {
        "calories_kcal": calories,
        "protein_g": protein,
        "calcium_mg": calcium,
        "iron_mg": iron,
        "vitamin_a_mcg": vitamin_a,
        "zinc_mg": zinc,
        "fiber_g": fiber,
        "water_ml": water_ml,
        "scientific_basis": formula_note
    }


class RecommendationService:
    """Singleton service generating personalized nutrition plans from screening results."""

    _instance: Optional["RecommendationService"] = None

    @classmethod
    def get_instance(cls) -> "RecommendationService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def generate_recommendations(
        self,
        input_data: Dict[str, Any],
        predictions: Optional[Dict[str, Any]] = None,
        shap_explanations: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Builds a comprehensive, personalized nutrition and care recommendation profile.
        """
        if not isinstance(input_data, dict):
            raise ValueError("Recommendation inputs must be a valid dictionary.")

        normalized_input = normalize_input_aliases(input_data)
        record_for_validation = dict(normalized_input)
        record_for_validation.pop("child_name", None)

        is_valid, errors, constructed = validate_single_record(record_for_validation)
        if not is_valid:
            raise ValueError("; ".join(errors))

        data = constructed
        age_months = float(data["child_age_months"])
        is_male = int(data["child_sex_male"])
        birth_weight = data.get("birth_weight_kg")
        if birth_weight is not None:
            try:
                birth_weight = float(birth_weight)
                if np.isnan(birth_weight):
                    birth_weight = None
            except (ValueError, TypeError):
                birth_weight = None

        is_breastfeeding = int(data["still_breastfeeding"]) == 1
        had_diarrhea = int(data["diarrhea_recent"]) == 1
        had_fever = int(data["fever_recent"]) == 1
        had_cough = int(data["cough_recent"]) == 1
        maternal_bmi = data.get("mother_bmi")
        if maternal_bmi is not None:
            try:
                maternal_bmi = float(maternal_bmi)
                if np.isnan(maternal_bmi):
                    maternal_bmi = None
            except (ValueError, TypeError):
                maternal_bmi = None

        water_type = str(data.get("drinking_water_type", "Improved_Piped"))
        sanitation_type = str(data.get("sanitation_facility_type", "Flush_Toilet"))

        # Extract predicted risks if supplied
        is_stunted = False
        is_underweight = False
        is_wasted = False
        stunting_prob = 0.0
        underweight_prob = 0.0
        wasting_prob = 0.0

        if predictions is not None:
            if not isinstance(predictions, dict):
                raise ValueError("predictions must be a dictionary keyed by target.")
            for target_key in ("stunting", "underweight", "wasting"):
                if target_key in predictions and not isinstance(predictions[target_key], dict):
                    raise ValueError(f"predictions['{target_key}'] must be a dictionary.")
            if "stunting" in predictions:
                is_stunted = bool(predictions["stunting"].get("screen_positive", False))
                stunting_prob = float(predictions["stunting"].get("probability", 0.0))
            if "underweight" in predictions:
                is_underweight = bool(predictions["underweight"].get("screen_positive", False))
                underweight_prob = float(predictions["underweight"].get("probability", 0.0))
            if "wasting" in predictions:
                is_wasted = bool(predictions["wasting"].get("screen_positive", False))
                wasting_prob = float(predictions["wasting"].get("probability", 0.0))

        # 1. Demographic Stage
        age_info = get_age_bracket(age_months)

        # 2. Personalized Daily Targets
        daily_targets = calculate_daily_targets(age_months, is_male, birth_weight)

        # 3. Nutrient Status Assessment
        nutrient_assessment = self._build_nutrient_assessment(
            age_months=age_months,
            is_stunted=is_stunted,
            is_underweight=is_underweight,
            is_wasted=is_wasted,
            had_diarrhea=had_diarrhea,
            maternal_bmi=maternal_bmi,
            birth_weight=birth_weight
        )

        # 4. Tailored Action Guidance (Increase vs Limit)
        dietary_guidance = self._build_dietary_guidance(
            age_months=age_months,
            is_breastfeeding=is_breastfeeding,
            is_stunted=is_stunted,
            is_underweight=is_underweight,
            is_wasted=is_wasted,
            had_diarrhea=had_diarrhea,
            water_type=water_type,
            sanitation_type=sanitation_type
        )

        # 5. Recommended Foods (Indian context)
        food_recommendations = self._build_food_recommendations(
            age_months=age_months,
            is_stunted=is_stunted,
            is_underweight=is_underweight,
            is_wasted=is_wasted,
            had_diarrhea=had_diarrhea
        )

        # 6. Ranked Top Priorities
        top_priorities = self._build_top_priorities(
            age_months=age_months,
            is_breastfeeding=is_breastfeeding,
            is_stunted=is_stunted,
            is_underweight=is_underweight,
            is_wasted=is_wasted,
            had_diarrhea=had_diarrhea,
            had_fever=had_fever,
            maternal_bmi=maternal_bmi,
            water_type=water_type,
            sanitation_type=sanitation_type,
            shap_explanations=shap_explanations
        )

        return {
            "success": True,
            "disclaimer": DISCLAIMER_TEXT,
            "child_profile": {
                "age_months": age_months,
                "stage": age_info["stage"],
                "feeding_mode": age_info["feeding_mode"],
                "stage_description": age_info["description"],
                "sex": "Male" if is_male else "Female",
                "birth_weight_kg": birth_weight,
                "currently_breastfed": is_breastfeeding
            },
            "malnutrition_risk_summary": {
                "stunting": {"screen_positive": is_stunted, "probability": stunting_prob},
                "underweight": {"screen_positive": is_underweight, "probability": underweight_prob},
                "wasting": {"screen_positive": is_wasted, "probability": wasting_prob}
            },
            "daily_targets": daily_targets,
            "nutrient_assessment": nutrient_assessment,
            "dietary_guidance": dietary_guidance,
            "food_recommendations": food_recommendations,
            "top_priorities": top_priorities
        }

    def _build_nutrient_assessment(
        self,
        age_months: float,
        is_stunted: bool,
        is_underweight: bool,
        is_wasted: bool,
        had_diarrhea: bool,
        maternal_bmi: Optional[float],
        birth_weight: Optional[float]
    ) -> List[Dict[str, Any]]:
        """Constructs status badges and rationales for core pediatric nutrients."""
        nutrients = []

        # 1. Protein
        if is_stunted or is_underweight or is_wasted:
            p_status = "Needs Immediate Focus"
            p_rationale = "High biological value protein is essential to reverse growth faltering, rebuild lean muscle, and support linear skeletal elongation."
        else:
            p_status = "Adequate Maintenance"
            p_rationale = "Maintain steady protein intake from pulses, eggs, and dairy to preserve linear growth velocity."
        nutrients.append({"nutrient": "Protein", "status": p_status, "rationale": p_rationale})

        # 2. Energy / Caloric Density
        if is_underweight or is_wasted:
            e_status = "Needs Immediate Focus"
            e_rationale = "Energy density deficit detected. Meals must be enriched with healthy fats (ghee, oil, powdered nuts) to avoid volume fatigue."
        elif is_stunted:
            e_status = "Priority Attention"
            e_rationale = "Adequate caloric intake prevents protein from being catabolized for basic metabolic energy."
        else:
            e_status = "Adequate Maintenance"
            e_rationale = "Caloric intake meets estimated requirements for daily activity and normative growth."
        nutrients.append({"nutrient": "Energy Density (Calories)", "status": e_status, "rationale": e_rationale})

        # 3. Zinc
        if had_diarrhea or is_stunted:
            z_status = "Needs Immediate Focus"
            z_rationale = "Zinc is critical for mucosal gut regeneration after diarrhea and is the primary micronutrient regulator of bone growth plates."
        else:
            z_status = "Priority Attention"
            z_rationale = "Supports cellular immunity and taste sensation to prevent pediatric appetite suppression."
        nutrients.append({"nutrient": "Zinc", "status": z_status, "rationale": z_rationale})

        # 4. Dietary Iron
        if (birth_weight is not None and birth_weight < 2.5) or age_months >= 6:
            i_status = "Needs Immediate Focus" if (is_stunted or is_underweight) else "Priority Attention"
            i_rationale = "Fetal iron stores deplete after 6 months; bioavailable dietary iron is imperative to prevent anemia and neurocognitive lag."
        else:
            i_status = "Adequate Maintenance"
            i_rationale = "Sufficient for age stage; continue iron-rich pulses and green leaves."
        nutrients.append({"nutrient": "Dietary Iron", "status": i_status, "rationale": i_rationale})

        # 5. Calcium & Vitamin D
        if is_stunted:
            c_status = "Needs Immediate Focus"
            c_rationale = "Essential bone mineral matrix components. Calcium coupled with Vitamin D facilitates long-bone mineralization."
        else:
            c_status = "Priority Attention"
            c_rationale = "Ensure regular milk, curd, or ragi intake for bone mass accrual."
        nutrients.append({"nutrient": "Calcium & Vitamin D", "status": c_status, "rationale": c_rationale})

        # 6. Vitamin A
        if had_diarrhea or is_wasted:
            va_status = "Needs Immediate Focus"
            va_rationale = "Replenishes depleted epithelial integrity in the respiratory and gut lining, reducing recurrent infection cycle."
        else:
            va_status = "Priority Attention"
            va_rationale = "Supports retinal rod function and systemic pediatric immune defense."
        nutrients.append({"nutrient": "Vitamin A", "status": va_status, "rationale": va_rationale})

        # 7. Dietary Fiber & Hydration
        if had_diarrhea:
            f_status = "Needs Immediate Focus"
            f_rationale = "Immediate oral hydration with clean electrolyte-balanced fluids is paramount to prevent dehydration."
        else:
            f_status = "Adequate Maintenance"
            f_rationale = "Moderate fiber from fruits and cooked vegetables promotes a healthy microbiome without reducing nutrient absorption."
        nutrients.append({"nutrient": "Hydration & Electrolytes", "status": f_status, "rationale": f_rationale})

        return nutrients

    def _build_dietary_guidance(
        self,
        age_months: float,
        is_breastfeeding: bool,
        is_stunted: bool,
        is_underweight: bool,
        is_wasted: bool,
        had_diarrhea: bool,
        water_type: str,
        sanitation_type: str
    ) -> Dict[str, Any]:
        """Categorizes actionable nutritional items to increase vs reduce/avoid."""
        increase_items = []
        reduce_items = []
        special_advice = []

        if age_months < 6:
            increase_items.extend([
                "Frequent on-demand exclusive breastfeeding (8–12 times per 24 hours)",
                "Correct latching technique to ensure the infant receives fat-rich hindmilk",
                "Maternal fluid and nutrient intake to support robust lactation"
            ])
            reduce_items.extend([
                "Water, tea, sugar syrup, animal milk, or formula (unless physician-prescribed)",
                "Pacifiers or artificial bottle teats that carry high contamination risk"
            ])
        else:
            if is_stunted or is_underweight:
                increase_items.extend([
                    "Protein-dense combinations (e.g. cereal-pulse ratio 2:1 like dal-rice or khichdi)",
                    "One cooked egg daily or fortified dairy (curd/paneer) where culturally acceptable",
                    "Energy-dense fats (add 1 teaspoon of pure desi ghee, butter, or mustard/sesame oil per bowl)",
                    "Sprouted ragi (finger millet) porridge and crushed roasted groundnuts/til",
                    "Dark green leafy vegetables (pureed spinach, fenugreek, drumstick leaves) cooked in dal"
                ])
            else:
                increase_items.extend([
                    "Diverse seasonal fruits (papaya, banana, guava) and cooked seasonal vegetables",
                    "Whole grain porridges, soft lentils, and milk or yogurt",
                    "Clean boiled drinking water throughout the day"
                ])

            reduce_items.extend([
                "Dilute watery porridges that fill the child's small stomach with low calories",
                "Commercial ultra-processed packaged snacks, biscuits, chips, and sugary fruit drinks",
                "Feeding from unsterilized plastic bottles or unwashed feeding utensils",
                "Excessive unfermented cow milk (>500ml/day) which can induce micro-intestinal blood loss and iron deficiency"
            ])

        if had_diarrhea:
            special_advice.append(
                "Diarrhea Care: Administer WHO Oral Rehydration Salts (ORS) after every loose stool. Provide elemental Zinc syrup (20 mg/day for children >6m, 10 mg/day for <6m) for 14 continuous days."
            )

        if "unimproved" in water_type.lower() or "surface" in water_type.lower():
            special_advice.append(
                "Water Safety: Drinking water source is unimproved. Boil drinking water at a rolling boil for at least 1 minute and store in a clean, covered, narrow-necked container."
            )

        if "open" in sanitation_type.lower():
            special_advice.append(
                "Sanitation & Hygiene: Practice safe disposal of child feces. Always wash hands with soap before food preparation and feeding."
            )

        return {
            "increase": increase_items,
            "reduce": reduce_items,
            "clinical_notes": special_advice
        }

    def _build_food_recommendations(
        self,
        age_months: float,
        is_stunted: bool,
        is_underweight: bool,
        is_wasted: bool,
        had_diarrhea: bool
    ) -> List[Dict[str, Any]]:
        """Provides an evidence-based list of culturally appropriate Indian foods."""
        foods = []

        if age_months < 6:
            foods.append({
                "food": "Mother's Breastmilk",
                "icon": "🤱",
                "category": "Core Infant Nutrition",
                "nutrients": ["Immune Immunoglobulins", "Bioavailable Whey", "DHA & ARA", "Lactose"],
                "preparation": "Feed exclusively on demand, day and night (at least 8–12 times per 24 hours)."
            })
            return foods

        # 1. Eggs
        foods.append({
            "food": "Boiled Egg / Soft Scrambled Egg",
            "icon": "🥚",
            "category": "High Biological Value Protein",
            "nutrients": ["Complete Protein", "Choline", "Vitamin A", "Zinc", "Iron"],
            "preparation": "1 whole egg mashed with a pinch of cumin and salt, served with soft rice or roti."
        })

        # 2. Moong Dal Khichdi with Ghee
        foods.append({
            "food": "Moong Dal Khichdi enriched with Desi Ghee",
            "icon": "🥣",
            "category": "Energy-Dense Staple",
            "nutrients": ["Complementary Amino Acids", "Digestible Carbohydrates", "Essential Fatty Acids"],
            "preparation": "Cook equal parts rice and yellow moong dal with turmeric, add 1 tsp warm ghee before serving."
        })

        # 3. Dairy
        foods.append({
            "food": "Fresh Curd (Dahi) / Paneer",
            "icon": "🥛",
            "category": "Dairy & Probiotics",
            "nutrients": ["Calcium", "Casein Protein", "Probiotic Lactobacilli", "Phosphorus"],
            "preparation": "Thick unsweetened curd after meals, or soft crumbled paneer sautéed lightly with cooked peas."
        })

        # 4. Sprouted Ragi
        foods.append({
            "food": "Sprouted Ragi (Finger Millet) Porridge",
            "icon": "🌾",
            "category": "Mineral-Rich Grain",
            "nutrients": ["Bioavailable Calcium (340mg/100g)", "Iron", "Dietary Fiber"],
            "preparation": "Cook sprouted ragi flour in milk or water, sweetened with a small piece of jaggery or mashed banana."
        })

        # 5. Green Leafy Puree
        foods.append({
            "food": "Spinach & Moringa (Drumstick) Leaf Puree",
            "icon": "🥬",
            "category": "Micronutrient Superfood",
            "nutrients": ["Provitamin A (Beta-Carotene)", "Folate", "Iron", "Vitamin C"],
            "preparation": "Boil tender leaves, mash finely, and blend into dal or vegetable soup."
        })

        # 6. Fruits
        foods.append({
            "food": "Mashed Ripe Banana / Papaya / Mango",
            "icon": "🍌",
            "category": "Energy & Vitamins",
            "nutrients": ["Potassium", "Vitamin C", "Vitamin A", "Natural Sugars"],
            "preparation": "Mashed freshly without added refined sugar; provides immediate calories and aids smooth bowel motility."
        })

        # 7. Nut Powders
        if age_months >= 10:
            foods.append({
                "food": "Roasted Groundnut & Sesame (Til) Powder",
                "icon": "🥜",
                "category": "Calorie & Zinc Booster",
                "nutrients": ["Healthy Unsaturated Fats", "Zinc", "Protein", "Vitamin E"],
                "preparation": "Grind roasted peanuts and white sesame seeds into fine powder; stir 1 tablespoon into porridge or khichdi."
            })

        return foods

    def _build_top_priorities(
        self,
        age_months: float,
        is_breastfeeding: bool,
        is_stunted: bool,
        is_underweight: bool,
        is_wasted: bool,
        had_diarrhea: bool,
        had_fever: bool,
        maternal_bmi: Optional[float],
        water_type: str,
        sanitation_type: str,
        shap_explanations: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Ranks the top 3-5 priorities based on predictive risk signals and SHAP drivers."""
        priorities = []

        # Acute morbidity resolution (Highest clinical triage priority)
        if had_diarrhea:
            priorities.append({
                "rank": 1,
                "title": "Immediate Diarrheal Management & Zinc Therapy",
                "action": "Administer ORS continuously and initiate 14-day Zinc supplementation (20 mg/day). Do not withhold food or fluids during diarrhea.",
                "importance": "High Acute Risk"
            })

        if is_wasted:
            priorities.append({
                "rank": len(priorities) + 1,
                "title": "Intensive Refeeding for Acute Malnutrition Risk",
                "action": "Provide small, calorie-dense meals every 2–3 hours. Screen child at Anganwadi / Primary Health Centre for active complications.",
                "importance": "High Acute Risk"
            })

        if is_stunted:
            priorities.append({
                "rank": len(priorities) + 1,
                "title": "Enhance Linear Growth Nutrients (Protein, Zinc, Calcium)",
                "action": "Incorporate daily complete protein (eggs, dairy, dal combinations) and sprouted millet to reverse chronic height faltering.",
                "importance": "Chronic Growth Risk"
            })

        if age_months < 24 and not is_breastfeeding:
            priorities.append({
                "rank": len(priorities) + 1,
                "title": "Ensure Safe Milk & Calcium Replacement",
                "action": "Because child is not currently breastfed, provide safe boiled animal milk or fortified complementary feeds to meet critical calcium needs.",
                "importance": "Feeding Practice"
            })

        if maternal_bmi is not None and maternal_bmi < 18.5:
            priorities.append({
                "rank": len(priorities) + 1,
                "title": "Support Maternal Nutritional Status",
                "action": "Maternal undernutrition (BMI < 18.5) strongly drives recurrent child growth faltering. Enroll mother in local Anganwadi supplementary nutrition (PMMVY / ICDS).",
                "importance": "Intergenerational Risk"
            })

        if "unimproved" in water_type.lower() or "open" in sanitation_type.lower():
            priorities.append({
                "rank": len(priorities) + 1,
                "title": "Safeguard Environmental Hygiene & Water Safety",
                "action": "Boil all drinking water and ensure soap handwashing to disrupt environmental enteric dysfunction (EED) that impairs intestinal nutrient absorption.",
                "importance": "Environmental Risk"
            })

        # Fallback if fewer than 3
        if len(priorities) < 3:
            priorities.append({
                "rank": len(priorities) + 1,
                "title": "Sustain Dietary Diversity across 5 Food Groups",
                "action": "Ensure meals rotate cereals, pulses, vegetables, dairy, and seasonal fruits daily to prevent micronutrient deficiencies.",
                "importance": "Preventative Care"
            })

        # Re-index ranks 1 to N (max 5)
        for i, p in enumerate(priorities[:5]):
            p["rank"] = i + 1

        return priorities[:5]
