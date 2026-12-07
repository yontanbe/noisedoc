"""Plain language knowledge base for each fault NoiseDoc can rank."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Fault:
    name_en: str
    name_he: str
    sound_en: str
    sound_he: str
    check_en: str
    check_he: str
    questions_en: list[str] = field(default_factory=list)
    questions_he: list[str] = field(default_factory=list)


FAULTS: dict[str, Fault] = {
    "wheel_bearing": Fault(
        "Wheel bearing", "מיסב גלגל",
        "a humming or droning noise", "זמזום או המהום",
        "Lift the car and spin the wheel by hand, feeling for roughness or play at 12 and 6 o'clock.",
        "להרים את הרכב, לסובב את הגלגל ביד ולבדוק חספוס או חופש בתנועה למעלה ולמטה.",
        ["Does the hum get louder when you swerve gently left or right? The side that gets loaded is usually the bad one."],
        ["הזמזום מתחזק כשמטים קלות שמאלה או ימינה? בדרך כלל הצד שמקבל עומס הוא הפגום."],
    ),
    "tire_wheel": Fault(
        "Tire or wheel (flat spot, bulge, imbalance)", "צמיג או חישוק (שטח שטוח, בליטה, חוסר איזון)",
        "a rhythmic thumping that follows the wheels", "חבטה קצבית שהולכת עם סיבוב הגלגלים",
        "Check the tires for bulges or uneven wear and do a wheel balance.",
        "לבדוק את הצמיגים לבליטות או שחיקה לא אחידה ולעשות איזון גלגלים.",
        ["Is there a vibration in the steering wheel or the seat at the same speed?"],
        ["יש גם רעידה בהגה או במושב באותה מהירות?"],
    ),
    "cv_joint": Fault(
        "CV joint", "מפרק הומוקינטי (CV)",
        "a clicking noise", "קליקים",
        "Check the CV boots for tears and grease, then test with a slow full lock turn.",
        "לבדוק שהגומיות של המפרקים לא קרועות ואין גריז מסביב, ואז לבדוק בסיבוב איטי עם הגה עד הסוף.",
        ["Is the clicking louder when you turn sharply at low speed, like in a parking lot?"],
        ["הקליקים חזקים יותר בפנייה חדה ובמהירות נמוכה, כמו בחניון?"],
    ),
    "brake_squeal": Fault(
        "Brakes (pads or rotor)", "בלמים (רפידות או דיסק)",
        "a high pitched squeal", "צפצוף גבוה",
        "Check pad thickness and the wear indicator tab, and look at the rotor surface.",
        "לבדוק את עובי הרפידות ואת לשונית חיווי השחיקה, ולהסתכל על פני הדיסק.",
        ["Does the squeal happen only while braking, or also when coasting?"],
        ["הצפצוף מופיע רק בזמן בלימה, או גם בגלישה בלי בלם?"],
    ),
    "belt_squeal": Fault(
        "Drive belt or pulley", "רצועה או גלגלת",
        "a squeal that changes with the engine", "צפצוף שמשתנה עם המנוע",
        "Check belt tension, glazing and cracks, and listen to the idler and tensioner pulleys.",
        "לבדוק מתיחות של הרצועה, סדקים וזיגוג, ולהקשיב לגלגלות המתיחה.",
        ["Does it squeal when the car is standing and you rev the engine or turn on the AC?"],
        ["יש צפצוף גם כשהרכב עומד ומעלים סיבובים או מדליקים מזגן?"],
    ),
    "engine_or_exhaust": Fault(
        "Engine, exhaust or engine mount", "מנוע, אגזוז או תושבת מנוע",
        "a drone that follows the engine rather than the road speed", "זמזום שהולך עם המנוע ולא עם מהירות הנסיעה",
        "Check the exhaust hangers and joints for leaks and the engine mounts for cracks.",
        "לבדוק תליות וחיבורים של האגזוז לדליפות, ואת תושבות המנוע לסדקים.",
        ["Does the noise change if you shift to neutral at the same speed?"],
        ["הרעש משתנה אם עוברים לניוטרל באותה מהירות?"],
    ),
    "loose_part": Fault(
        "Loose part or rattle", "חלק רופף או רעשן",
        "a rattle or knocking", "טרטור או נקישות",
        "Look for loose heat shields, trim and anything in the trunk or door pockets.",
        "לחפש מגני חום רופפים, כיסויים פלסטיק וחפצים בתא המטען או בכיסי הדלתות.",
        ["Does it happen on bumpy roads only?"],
        ["זה קורה רק בכביש משובש?"],
    ),
    "road_noise": Fault(
        "Normal road or tire noise", "רעש כביש או צמיגים רגיל",
        "a general road roar", "רעש כביש כללי",
        "Compare on a different road surface. If it changes a lot, it is mostly tire and road noise.",
        "להשוות על כביש עם אספלט אחר. אם זה משתנה מאוד, זה בעיקר רעש צמיגים וכביש.",
        ["Is it louder than it used to be, or did it start after new tires?"],
        ["הרעש חזק יותר ממה שהיה, או שהתחיל אחרי החלפת צמיגים?"],
    ),
    "electrical_hum": Fault(
        "Electrical hum (mains, transformer or compressor)", "זמזום חשמלי (רשת, שנאי או מדחס)",
        "a constant electrical hum", "זמזום חשמלי קבוע",
        "Check if the hum stops when that device is unplugged. A loud compressor or transformer hum may need a technician.",
        "לבדוק אם הזמזום נעלם כשמנתקים את המכשיר מהחשמל. זמזום חזק של מדחס או שנאי מצריך טכנאי.",
        ["Does the hum stay the same all the time, or start and stop in cycles?"],
        ["הזמזום קבוע כל הזמן, או מתחיל ונפסק במחזורים?"],
    ),
    "motor_imbalance": Fault(
        "Motor or drum imbalance", "חוסר איזון במנוע או בתוף",
        "a low droning vibration", "רעידה נמוכה ומזמזמת",
        "Check the load is balanced, the machine is level, and the shipping bolts were removed.",
        "לבדוק שהעומס מאוזן, שהמכשיר מפולס ושברגי ההובלה הוסרו.",
        ["Does it happen only at high spin speed?"],
        ["זה קורה רק בסחיטה במהירות גבוהה?"],
    ),
    "appliance_bearing": Fault(
        "Bearing in the motor or drum", "מיסב במנוע או בתוף",
        "a steady humming or grinding", "זמזום קבוע או שחיקה",
        "Spin the drum or fan by hand with power off and feel for roughness.",
        "לסובב את התוף או המאוורר ביד כשהמכשיר מנותק ולבדוק אם יש חספוס.",
        ["Is it getting louder over weeks?"],
        ["הרעש מתחזק לאורך שבועות?"],
    ),
    "normal_operation": Fault(
        "Probably normal operation", "כנראה פעולה תקינה",
        "an operating noise", "רעש פעולה",
        "Compare with a recording from when the device was new or with a similar device.",
        "להשוות להקלטה מתקופה שהמכשיר היה חדש או למכשיר דומה.",
        ["Did the sound change recently?"],
        ["הצליל השתנה לאחרונה?"],
    ),
    "unclear": Fault(
        "Unclear", "לא ברור",
        "an unusual noise", "רעש חריג",
        "Record again closer to the source, with less wind and music.",
        "להקליט שוב קרוב יותר למקור הרעש, בלי רוח ובלי מוזיקה.",
        ["Can you record 10 seconds with the phone closer to the noise?"],
        ["אפשר להקליט 10 שניות עם הטלפון קרוב יותר לרעש?"],
    ),
}
