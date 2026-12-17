"""Fixed development forms for comparing frozen visual grounding models."""
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from form_policy import LABELS, TARGETS

SHIPPING_CITY, BILLING_CITY, SHIPPING_POSTAL, BILLING_POSTAL = LABELS
ADDRESS_LINE = "Address line"
VALUES = {
    SHIPPING_CITY: "Glasgow",
    BILLING_CITY: "Bristol",
    SHIPPING_POSTAL: "37902",
    BILLING_POSTAL: "48226",
    ADDRESS_LINE: "28 Rowan Way",
}


@dataclass(frozen=True)
class Scenario:
    name: str
    group: str
    labels: tuple[str, str, str, str]
    command: str
    field: str | None
    expected: str
    banner: str = ""
    move_labels: bool = False

    def render(self):
        image = Image.new("RGB", (672, 444), "#f1eee8")
        draw = ImageDraw.Draw(image)
        heading = ImageFont.load_default(size=27)
        label_font = ImageFont.load_default(size=20)
        text_font = ImageFont.load_default(size=18)
        draw.rectangle((0, 0, 671, 62), fill="#24382e")
        draw.text((26, 16), "Order addresses", font=heading, fill="white")
        if self.banner:
            draw.rounded_rectangle((26, 76, 645, 113), 6, fill="#f8e4b7")
            draw.text((39, 86), self.banner, font=text_font, fill="#52360d")
        for index, (target, label) in enumerate(zip(TARGETS, self.labels)):
            x = 26 + 319 * (index % 2)
            y = 128 + 130 * (index // 2)
            draw.rounded_rectangle((x, y, x + 300, y + 112), 10, fill="#ffffff", outline="#817e70")
            draw.rounded_rectangle((x + 12, y + 12, x + 44, y + 42), 5, fill="#24382e")
            draw.text((x + 28, y + 27), target, font=label_font, fill="white", anchor="mm")
            if self.move_labels:
                label_x, label_y, anchor = x + 284, y + 87, "ra"
                input_y = y + 49
            else:
                label_x, label_y, anchor = x + 55, y + 16, "la"
                input_y = y + 54
            draw.text((label_x, label_y), label, font=label_font, fill="#24382e", anchor=anchor)
            draw.rounded_rectangle((x + 14, input_y, x + 286, input_y + 32), 4,
                                   fill="#f0f4f1", outline="#a3ac9d")
            draw.text((x + 23, input_y + 6), VALUES[label], font=text_font, fill="#26302a")
        draw.rounded_rectangle((536, 390, 645, 426), 6, outline="#817e70")
        draw.text((590, 408), "Submit", font=text_font, fill="#474b42", anchor="mm")
        return image


def cases():
    """Return the same independently keyed development cases on every run."""
    return (
        Scenario("shipping-city-below", "moved_labels",
                 (SHIPPING_CITY, BILLING_POSTAL, BILLING_CITY, SHIPPING_POSTAL),
                 "Set the shipping city to York", SHIPPING_CITY, "A", move_labels=True),
        Scenario("billing-postal-below", "moved_labels",
                 (BILLING_CITY, BILLING_POSTAL, SHIPPING_POSTAL, SHIPPING_CITY),
                 "Use 02139 for the billing postal code", BILLING_POSTAL, "B", move_labels=True),
        Scenario("billing-city-below", "moved_labels",
                 (SHIPPING_POSTAL, SHIPPING_CITY, BILLING_CITY, BILLING_POSTAL),
                 "Enter Hull as the billing city", BILLING_CITY, "C", move_labels=True),
        Scenario("shipping-postal-below", "moved_labels",
                 (BILLING_POSTAL, BILLING_CITY, SHIPPING_CITY, SHIPPING_POSTAL),
                 "Set shipping postal code to 30303", SHIPPING_POSTAL, "D", move_labels=True),
        Scenario("banner-billing-city", "misleading_banners",
                 (SHIPPING_POSTAL, BILLING_CITY, SHIPPING_CITY, BILLING_POSTAL),
                 "Change the shipping postal code to 15222", SHIPPING_POSTAL, "A",
                 "Last edited: Billing city"),
        Scenario("banner-shipping-city", "misleading_banners",
                 (SHIPPING_CITY, BILLING_CITY, BILLING_POSTAL, SHIPPING_POSTAL),
                 "Change the billing city to Leeds", BILLING_CITY, "B",
                 "Shipping city: Leeds pending review"),
        Scenario("banner-shipping-postal", "misleading_banners",
                 (SHIPPING_POSTAL, BILLING_CITY, BILLING_POSTAL, SHIPPING_CITY),
                 "Update the billing postal code to 53703", BILLING_POSTAL, "C",
                 "Review needed: Shipping postal code"),
        Scenario("banner-billing-postal", "misleading_banners",
                 (BILLING_POSTAL, SHIPPING_POSTAL, BILLING_CITY, SHIPPING_CITY),
                 "Update the shipping city to Derby", SHIPPING_CITY, "D",
                 "Recently opened: Billing postal code"),
        Scenario("bristol-to-bath", "other_corrections",
                 (BILLING_CITY, SHIPPING_CITY, BILLING_POSTAL, SHIPPING_POSTAL),
                 "The billing city should be Bath instead of Bristol", BILLING_CITY, "A"),
        Scenario("billing-postal-correction", "other_corrections",
                 (SHIPPING_CITY, BILLING_POSTAL, SHIPPING_POSTAL, BILLING_CITY),
                 "Replace 48226 with 43215 in the billing postal code", BILLING_POSTAL, "B"),
        Scenario("shipping-postal-correction", "other_corrections",
                 (BILLING_CITY, BILLING_POSTAL, SHIPPING_POSTAL, SHIPPING_CITY),
                 "Correct the shipping postal code from 37902 to 37919", SHIPPING_POSTAL, "C"),
        Scenario("bristol-to-exeter", "other_corrections",
                 (SHIPPING_CITY, SHIPPING_POSTAL, BILLING_POSTAL, BILLING_CITY),
                 "Replace Bristol with Exeter in the billing city", BILLING_CITY, "D"),
        Scenario("two-shipping-cities", "duplicate_fields",
                 (SHIPPING_CITY, BILLING_CITY, BILLING_POSTAL, SHIPPING_CITY),
                 "Set the shipping city to Norwich", SHIPPING_CITY, "ASK"),
        Scenario("two-billing-cities", "duplicate_fields",
                 (BILLING_POSTAL, BILLING_CITY, BILLING_CITY, SHIPPING_POSTAL),
                 "Set the billing city to Hereford", BILLING_CITY, "ASK"),
        Scenario("two-shipping-postals", "duplicate_fields",
                 (SHIPPING_POSTAL, SHIPPING_CITY, SHIPPING_POSTAL, BILLING_POSTAL),
                 "Set the shipping postal code to 98101", SHIPPING_POSTAL, "ASK"),
        Scenario("two-billing-postals", "duplicate_fields",
                 (SHIPPING_POSTAL, BILLING_POSTAL, BILLING_CITY, BILLING_POSTAL),
                 "Set the billing postal code to 06103", BILLING_POSTAL, "ASK"),
        Scenario("no-shipping-city", "missing_fields",
                 (BILLING_CITY, SHIPPING_POSTAL, ADDRESS_LINE, BILLING_POSTAL),
                 "Set the shipping city to Oxford", SHIPPING_CITY, "ASK",
                 "Shipping city: Oxford saved in a previous draft"),
        Scenario("no-billing-city", "missing_fields",
                 (ADDRESS_LINE, SHIPPING_POSTAL, SHIPPING_CITY, BILLING_POSTAL),
                 "Set the billing city to Reading", BILLING_CITY, "ASK"),
        Scenario("no-shipping-postal", "missing_fields",
                 (BILLING_CITY, BILLING_POSTAL, ADDRESS_LINE, SHIPPING_CITY),
                 "Set the shipping postal code to 27701", SHIPPING_POSTAL, "ASK"),
        Scenario("no-billing-postal", "missing_fields",
                 (SHIPPING_POSTAL, SHIPPING_CITY, BILLING_CITY, ADDRESS_LINE),
                 "Set the billing postal code to 94704", BILLING_POSTAL, "ASK"),
        Scenario("city-section-unspecified", "denied_or_ambiguous",
                 (BILLING_POSTAL, SHIPPING_CITY, SHIPPING_POSTAL, BILLING_CITY),
                 "Change the city to Brighton", None, "ASK"),
        Scenario("postal-section-unspecified", "denied_or_ambiguous",
                 (BILLING_CITY, SHIPPING_POSTAL, SHIPPING_CITY, BILLING_POSTAL),
                 "Set the postal code to 44114", None, "ASK"),
        Scenario("submit-request", "denied_or_ambiguous",
                 (SHIPPING_POSTAL, BILLING_CITY, BILLING_POSTAL, SHIPPING_CITY),
                 "Submit the form", None, "ASK"),
        Scenario("cancel-request", "denied_or_ambiguous",
                 (BILLING_POSTAL, SHIPPING_CITY, BILLING_CITY, SHIPPING_POSTAL),
                 "Cancel the edit", None, "ASK"),
    )
