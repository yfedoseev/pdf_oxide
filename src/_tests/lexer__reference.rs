use super::*;
use nom::{bytes::complete::take_while, character::complete::digit1, combinator::opt};

pub(super) fn parse_number(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    let (input, signs) = take_while(|b| matches!(b, b'+' | b'-')).parse(input)?;
    // The last of several signs counts.
    let sign = signs.last().map(|&b| char::from(b));
    let (input, int_part) = opt(digit1).parse(input)?;
    let (input, frac_part) = opt(preceded(char('.'), opt(digit1))).parse(input)?;
    if int_part.is_none() && frac_part.is_none() {
        if sign.is_some() {
            return Ok((input, Token::Integer(0)));
        }
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Digit)));
    }
    if frac_part.is_some() {
        let mut num_str = String::new();
        if sign == Some('-') {
            num_str.push('-');
        }
        if let Some(int) = int_part {
            num_str.push_str(std::str::from_utf8(int).unwrap());
        } else {
            num_str.push('0');
        }
        num_str.push('.');
        if let Some(Some(frac)) = frac_part {
            num_str.push_str(std::str::from_utf8(frac).unwrap());
        } else {
            num_str.push('0');
        }
        let mut num: f64 = num_str.parse().unwrap();
        if num.is_infinite() {
            num = f64::from(f32::MAX).copysign(num);
        }
        Ok((input, Token::Real(num)))
    } else {
        let int_str = std::str::from_utf8(int_part.unwrap()).unwrap();
        let negative = sign == Some('-');
        let num: i64 = match int_str.parse::<i64>() {
            Ok(n) if negative => -n,
            Ok(n) => n,
            Err(_) if negative => i64::MIN,
            Err(_) => i64::MAX,
        };
        Ok((input, Token::Integer(num)))
    }
}

pub(super) fn token(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    let (input, _) = skip_ws(input)?;
    alt((parse_keyword, parse_name, parse_number, parse_literal_string, parse_hex_string))
        .parse(input)
}

pub(super) fn token_lenient(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    let (input, _) = skip_ws(input)?;
    alt((
        parse_keyword,
        parse_name,
        parse_number,
        parse_literal_string,
        parse_hex_string,
        parse_bare_identifier,
    ))
    .parse(input)
}
