"""
Disease Knowledge Base for PlantCare AI.
Provides structured information, symptoms, general care recommendations,
and organic prevention advice for supported plant health classes.
"""

from typing import Dict, Any

DISEASE_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    "Healthy_Leaf": {
        "display_name": "Healthy Plant Leaf",
        "category": "Healthy",
        "severity": "None",
        "overview": (
            "The plant leaf exhibits normal cell structure, uniform pigmentation, "
            "and no visible pathogenous lesions or necrotic spots."
        ),
        "visual_indicators": [
            "Vibrant, even green coloration",
            "Smooth texture without yellow halos or brown spots",
            "Firm structural integrity and clean veins"
        ],
        "general_care": [
            "Maintain balanced watering schedule (avoid over-watering)",
            "Ensure proper soil drainage and adequate sunlight exposure",
            "Apply organic compost every 4-6 weeks during growing season"
        ],
        "prevention": [
            "Inspect leaf undersides weekly for early pest detection",
            "Sanitize pruning tools between plants",
            "Keep canopy spaced to allow adequate air circulation"
        ]
    },
    "Tomato_Early_Blight": {
        "display_name": "Tomato Early Blight (Alternaria solani)",
        "category": "Fungal Infection",
        "severity": "Moderate",
        "overview": (
            "A common fungal disease affecting tomatoes and potatoes. It causes leaf "
            "spotting, premature leaf drop, and reduced fruit yield if left unmanaged."
        ),
        "visual_indicators": [
            "Dark brown to black spots with characteristic concentric rings ('target' appearance)",
            "Yellow halo surrounding brown necrotic lesions",
            "Older leaves near bottom of plant affected first"
        ],
        "general_care": [
            "Prune infected lower leaves immediately and dispose of them properly",
            "Apply copper-based organic fungicide or neem oil spray early",
            "Avoid overhead irrigation; water directly at the root base"
        ],
        "prevention": [
            "Practice 3-4 year crop rotation with non-solanaceous crops",
            "Apply organic straw mulch around plant base to prevent soil splash back",
            "Space plants generously to promote rapid leaf drying"
        ]
    },
    "Tomato_Late_Blight": {
        "display_name": "Tomato Late Blight (Phytophthora infestans)",
        "category": "Oomycete / Water Mold",
        "severity": "High",
        "overview": (
            "A fast-spreading pathogen capable of destroying entire crops within days under cool, "
            "humid conditions. Requires immediate intervention."
        ),
        "visual_indicators": [
            "Large, dark water-soaked lesions on leaves and stems",
            "White fuzzy spore growth on leaf undersides in high humidity",
            "Rapid wilting and browning of entire stems"
        ],
        "general_care": [
            "Isolate affected plants immediately to prevent airborne spore dispersion",
            "Apply bio-fungicides or bio-control agents (e.g., Bacillus subtilis)",
            "Remove severe infections cleanly and destroy plant debris (do not compost)"
        ],
        "prevention": [
            "Plant resistant tomato cultivars whenever available",
            "Monitor local weather alerts for late blight outbreaks",
            "Ensure drip irrigation and high morning air ventilation"
        ]
    },
    "Potato_Early_Blight": {
        "display_name": "Potato Early Blight (Alternaria solani)",
        "category": "Fungal Infection",
        "severity": "Moderate",
        "overview": (
            "A fungal pathogen affecting foliage and tubers. Leaves develop dark spots, "
            "reducing photosynthetic capacity and tuber development."
        ),
        "visual_indicators": [
            "Small dark spots expanding into irregular brown lesions with concentric rings",
            "Severe yellowing (chlorosis) of surrounding leaf tissue",
            "Foliage curling and dropping prematurely"
        ],
        "general_care": [
            "Remove affected leaves to reduce inoculum load",
            "Apply protective organic sprays such as bio-fungicide or copper soap",
            "Ensure optimal potassium and nitrogen soil balance"
        ],
        "prevention": [
            "Utilize certified disease-free seed potatoes",
            "Mulch heavily to block spore splash from soil to lower foliage",
            "Destroy crop residues after harvest"
        ]
    },
    "Potato_Late_Blight": {
        "display_name": "Potato Late Blight (Phytophthora infestans)",
        "category": "Oomycete / Water Mold",
        "severity": "High",
        "overview": (
            "Historically devastating plant pathogen that attacks foliage and tubers, causing "
            "rapid foliage decay and tuber rot."
        ),
        "visual_indicators": [
            "Irregular pale green water-soaked spots turning dark brown to black",
            "White downy mildew growth on underside of leaves under humid conditions",
            "Foul odor in severely affected foliage patches"
        ],
        "general_care": [
            "Cut and burn affected vines immediately if widespread",
            "Apply approved organic copper fungicides promptly",
            "Ensure tubers are well hilled up with soil to prevent spore washout to tubers"
        ],
        "prevention": [
            "Destroy volunteer potato plants that can harbor overwintering spores",
            "Avoid high overhead sprinkler watering",
            "Harvest during dry weather conditions"
        ]
    },
    "Corn_Common_Rust": {
        "display_name": "Corn Common Rust (Puccinia sorghi)",
        "category": "Fungal Rust",
        "severity": "Moderate",
        "overview": (
            "A airborne fungal disease causing powdery rust-colored pustules on upper "
            "and lower leaf surfaces of maize."
        ),
        "visual_indicators": [
            "Cinnamon-brown to reddish-brown oval pustules on both leaf surfaces",
            "Ruptured leaf epidermis releasing powdery rusty spores",
            "Leaf chlorosis and death in heavy infections"
        ],
        "general_care": [
            "Apply organic sulfur or copper-based fungicides if caught in early stages",
            "Ensure plants receive balanced fertilization without excessive nitrogen",
            "Remove heavily infected lower leaf foliage"
        ],
        "prevention": [
            "Select rust-resistant corn hybrids",
            "Plant early in the season to mature before spore counts peak",
            "Destroy crop debris following harvest"
        ]
    }
}

DEFAULT_DISEASE_INFO = {
    "display_name": "Unknown Plant Condition",
    "category": "Unclassified",
    "severity": "Unknown",
    "overview": (
        "The model detected an unmapped or generalized leaf condition. "
        "Detailed disease metadata for this specific label is currently pending."
    ),
    "visual_indicators": [
        "Atypical leaf spots or discoloration",
        "Altered foliage pigmentation",
        "Localized leaf surface changes"
    ],
    "general_care": [
        "Monitor plant closely for spreading symptoms",
        "Ensure appropriate light, soil moisture, and humidity levels",
        "Consult a local agricultural extension specialist for confirmation"
    ],
    "prevention": [
        "Maintain clean garden hygiene and leaf drying conditions",
        "Avoid unnecessary physical leaf damage or moisture buildup"
    ]
}


def get_disease_info(class_name: str) -> Dict[str, Any]:
    """
    Retrieve structured disease metadata for a given class label.
    Falls back to DEFAULT_DISEASE_INFO if class is not in the knowledge base.
    """
    # Clean class name string
    cleaned_key = class_name.strip()
    if cleaned_key in DISEASE_KNOWLEDGE_BASE:
        return DISEASE_KNOWLEDGE_BASE[cleaned_key]
    
    # Try case-insensitive matching
    for key, info in DISEASE_KNOWLEDGE_BASE.items():
        if key.lower() == cleaned_key.lower():
            return info
            
    # Fallback default info with dynamic display name
    fallback = DEFAULT_DISEASE_INFO.copy()
    fallback["display_name"] = cleaned_key.replace("_", " ").title()
    return fallback
