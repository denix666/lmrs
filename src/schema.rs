//! Independent final validation for constrained output, with offline references.
use anyhow::Result;
use serde::{
    Deserialize, Deserializer,
    de::{self, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;

pub fn compile(schema: &Value) -> Result<jsonschema::Validator> {
    Ok(jsonschema::draft202012::options().offline().build(schema)?)
}

pub fn parse_unique(text: &str) -> Result<Value> {
    Ok(serde_json::from_str::<UniqueJson>(text)?.0)
}

struct UniqueJson(Value);

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct UniqueVisitor;
        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = UniqueJson;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("JSON without duplicate object keys")
            }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(Value::Null))
            }
            fn visit_bool<E: de::Error>(self, value: bool) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(Value::Bool(value)))
            }
            fn visit_i64<E: de::Error>(self, value: i64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(value.into()))
            }
            fn visit_u64<E: de::Error>(self, value: u64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(value.into()))
            }
            fn visit_f64<E: de::Error>(self, value: f64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(
                    serde_json::Number::from_f64(value)
                        .ok_or_else(|| E::custom("non-finite JSON number"))?
                        .into(),
                ))
            }
            fn visit_str<E: de::Error>(self, value: &str) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(value.into()))
            }
            fn visit_string<E: de::Error>(
                self,
                value: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson(value.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut sequence: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                while let Some(value) = sequence.next_element::<UniqueJson>()? {
                    values.push(value.0);
                }
                Ok(UniqueJson(Value::Array(values)))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut values = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if values.contains_key(&key) {
                        return Err(de::Error::custom("duplicate JSON object key"));
                    }
                    let value = map.next_value::<UniqueJson>()?;
                    values.insert(key, value.0);
                }
                Ok(UniqueJson(Value::Object(values)))
            }
        }
        deserializer.deserialize_any(UniqueVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn nested_duplicate_keys_and_external_references_are_rejected() {
        assert!(parse_unique(r#"{"outer":[{"a":1,"a":2}]}"#).is_err());
        assert_eq!(
            parse_unique(r#"{"outer":[{"a":1},{"a":2}]}"#).unwrap(),
            json!({"outer":[{"a":1},{"a":2}]})
        );
        assert!(compile(&json!({"$ref":"https://example.invalid/schema.json"})).is_err());
        let validator = compile(
            &json!({"type":"object","minProperties":2,"additionalProperties":{"type":"integer"}}),
        )
        .unwrap();
        assert!(!validator.is_valid(&json!({"a":1})));
        assert!(validator.is_valid(&json!({"a":1,"b":2})));
    }
}
