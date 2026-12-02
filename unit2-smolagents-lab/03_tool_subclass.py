"""[U2.1] A Tool subclass: explicit name, inputs, output_type and forward().

Use this form when the tool needs state or more metadata than a function gives.
"""

from smolagents import CodeAgent, Tool

from common import make_model


class CelsiusToFahrenheit(Tool):
    name = "celsius_to_fahrenheit"
    description = "Convert a temperature from degrees Celsius to degrees Fahrenheit."
    inputs = {
        "celsius": {
            "type": "number",
            "description": "The temperature in degrees Celsius.",
        }
    }
    output_type = "number"

    def forward(self, celsius: float) -> float:
        return celsius * 9 / 5 + 32


def build() -> CodeAgent:
    return CodeAgent(tools=[CelsiusToFahrenheit()], model=make_model(), max_steps=4)


if __name__ == "__main__":
    print(build().run("What is 30 degrees Celsius in Fahrenheit?"))
