"""Answer-only fidelity checks, without requiring verbatim claim wording."""
import ast
import re
from decimal import Decimal, InvalidOperation


def numeric_values(text):
    values=set()
    for value in re.findall(r'\d[\d,]*(?:\.\d+)?',text):
        try: values.add(str(Decimal(value.replace(',','')).normalize()))
        except InvalidOperation: pass
    words=['zero','one','two','three','four','five','six','seven','eight','nine','ten',
        'eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen','twenty']
    for n,word in enumerate(words):
        if re.search(r'\b'+word+r'\b',text,re.I):values.add(str(Decimal(n).normalize()))
    return values


def answer_only_arithmetic(formula, quote, expected):
    """A free-form explanation is not proof of a new numeric value."""
    if not isinstance(formula,str) or len(formula)>200:return False
    expression=formula.split('=',1)[0].strip()
    allowed=numeric_values(quote)
    def calculate(node):
        if isinstance(node,ast.Expression):return calculate(node.body)
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            value=Decimal(str(node.value))
            if str(value.normalize()) not in allowed:raise ValueError('Input value not in answer quote')
            return value
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
            left,right=calculate(node.left),calculate(node.right)
            if isinstance(node.op,ast.Add):return left+right
            if isinstance(node.op,ast.Sub):return left-right
            if isinstance(node.op,ast.Mult):return left*right
            return left/right
        raise ValueError('Only answer-grounded arithmetic is allowed')
    try:return calculate(ast.parse(expression,mode='eval'))==Decimal(expected)
    except (ValueError,SyntaxError,ArithmeticError):return False


def fidelity_errors(claim, case):
    errors=[]
    status=claim.get('answer_entailment')
    if status!='entailed':
        return ['Assertion is not established by its assigned answer span/context; retain unresolved source mapping']
    if not isinstance(claim.get('answer_entailment_reason'),str) or not claim['answer_entailment_reason'].strip():
        errors.append('Explain how the answer span/context entails this individual assertion')
    context=claim.get('answer_context') or claim.get('answer_quote') or ''
    # Question/history may resolve a pronoun or date, never source-only detail.
    allowed=context+' '+case.get('original_question','')+' '+str(case.get('conversation_history') or '')
    introduced=numeric_values(claim.get('claim',''))-numeric_values(allowed)
    resolutions=claim.get('numeric_resolutions',[])
    for value in introduced:
        valid=False
        for row in resolutions if isinstance(resolutions,list) else []:
            if not isinstance(row,dict):continue
            quote=row.get('answer_basis_quote');explanation=row.get('derivation')
            if (value in numeric_values(str(row.get('claim_value','')))
                and isinstance(quote,str) and quote.strip() and quote in context
                and answer_only_arithmetic(explanation,quote,value)):
                valid=True
        if not valid:errors.append('Extracted numeric value '+value+' is absent from the assigned answer/context; cite an answer-only derivation or mark unresolved')
    return errors
