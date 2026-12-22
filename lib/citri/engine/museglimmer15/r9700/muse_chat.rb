require_relative 'base'
require 'json'
require 'securerandom'
require_relative 'chat'
require_relative 'muse_sampling'

class Citri::Engine::MuseGlimmer15::R9700
  # Text turns and function calls in Muse Glimmer's GGUF chat template
  # (tokenizer.chat_template), rendered as the template renders them. Message
  # text is escaped as the template's esc() does and marked for Chat.tokens.
  # An image part, which the template renders as <|patch|>, becomes the
  # image's embeddings between <|image_start|> and <|image_end|>, as llama.cpp's
  # mtmd places Muse Glimmer images: here IMAGE, whose <|patch|> the server
  # expands into the image's tokens.
  class MuseChat
    IMAGE = '<|image_start|><|patch|><|image_end|>'
    IMAGE_TOKEN = '<|patch|>'

    attr_reader :tools, :images

    def initialize(messages, tools, choice, reasoning:)
      raise ArgumentError, 'messages must be a nonempty array' unless messages.is_a?(Array) && !messages.empty?
      raise ArgumentError, 'tool_choice must be auto or none' unless %w[auto none].include?(choice)
      raise ArgumentError, 'tools must be an array' unless tools.is_a?(Array)
      raise ArgumentError, "reasoning_effort must be one of #{MuseSampling::EFFORTS.join(', ')}" unless MuseSampling::EFFORTS.include?(reasoning)
      @messages, @reasoning = messages, reasoning
      @tools = choice == 'none' ? [] : tools
      @schemas = @tools.to_h do |tool|
        f = tool['function'] if tool.is_a?(Hash) && tool['type'] == 'function'
        raise ArgumentError, 'expected a function tool definition' unless f.is_a?(Hash) && f['name'].is_a?(String) && !f['name'].empty?
        params = f.fetch('parameters', {}) || {}
        raise ArgumentError, 'expected function parameters schema' unless params.is_a?(Hash) && params.fetch('properties', {}).is_a?(Hash)
        [f['name'], params.fetch('properties', {})]
      end
      @images = []
    end

    def prompt
      @images = []
      messages = @messages
      messages.each do |m|
        raise ArgumentError, 'invalid chat message' unless m.is_a?(Hash) && %w[system developer user assistant tool].include?(m['role'])
      end
      instructions = nil
      if %w[system developer].include?(messages.first['role'])
        instructions = content(messages.first['content'], strength: true)
        messages = messages.drop(1)
      end
      parts = [+'You are an open source large language model trained by Meta Superintelligence Labs',
               "Knowledge cutoff: #{MuseSampling::CUTOFF_DATE}.", "Current date: #{Time.now.strftime('%Y-%m-%d')}."]
      parts << instructions if instructions && !instructions.empty?
      parts << tool_definitions unless @tools.empty?
      unless instructions && unmarked(instructions).downcase.include?('reasoning strength:')
        parts << "Reasoning strength: #{MuseSampling::STRENGTHS.fetch(@reasoning)}."
      end
      parts << recipients
      text = +"<|start|>system<|message|>#{parts.join("\n\n")}<|eot|>"
      messages.each_with_index do |m, i|
        role = m['role']
        end_token = messages[i+1] && messages[i+1]['role'] == role ? '<|eom|>' : '<|eot|>'
        case role
        when 'system', 'developer'
          text << "<|start|>#{role}<|message|>#{content(m['content'])}<|eot|>"
        when 'user'
          text << "<|start|>user<|message|>#{content(m['content'])}<|eot|>"
        when 'tool'
          name = m['name'] || tool_name(m['tool_call_id'])
          raise ArgumentError, 'tool message has no name and no matching tool_call_id' unless name.is_a?(String) && !name.empty?
          text << "<|start|>tool #{mark(header(name))}<|message|><tool_output name=\"#{mark(attribute(name))}\">\n"
          text << "#{content(m['content'])}\n</tool_output><|eot|>"
        when 'assistant'
          reasoning = m['reasoning_content'] || m['reasoning']
          reasoning = nil if reasoning == ''
          text << "<|start|>assistant to=self<|message|>#{mark(escape(checked(reasoning)))}<|eom|>" if reasoning
          body = content(m['content'])
          calls = m['tool_calls']
          if calls && !(calls.is_a?(Array) && calls.empty?)
            raise ArgumentError, 'tool_calls must be an array' unless calls.is_a?(Array)
            text << "<|start|>assistant to=commentary<|message|>#{body}<|eom|>" unless body.empty?
            calls.each_with_index do |call, j|
              name, args = call_parts(call)
              text << "<|start|>assistant to=#{mark(header(name))}<|message|>#{render_call(name, args)}"
              text << (j == calls.size-1 ? end_token : '<|eom|>')
            end
          elsif !body.empty? || !reasoning
            recipient = m['recipient'] || 'user'
            end_turn = if recipient == 'user' then true
                       elsif %w[self commentary].include?(recipient) then false
                       else !!m['end_turn']
                       end
            text << "<|start|>assistant to=#{mark(header(recipient))}<|message|>#{body}#{end_turn ? '<|eot|>' : '<|eom|>'}"
          end
        end
      end
      text << '<|start|>assistant'
    end

    # A function call from the body of a message to a tool recipient, or nil
    # when it does not parse or names no known function.
    def parse_call(text)
      match = %r{\A\s*<atem:function_calls>\s*<atem:invoke name="([^"]*)">\s*(.*?)\s*</atem:invoke>\s*</atem:function_calls>\s*\z}m.match(text)
      return unless match
      name = unescape(match[1])
      return unless (properties = @schemas[name])
      args = {}
      rest = match[2]
      until rest.empty?
        param = %r{\A<atem:parameter name="([^"]*)">(.*?)</atem:parameter>\s*}m.match(rest)
        return unless param
        key, val = unescape(param[1]), param[2]
        schema = properties[key]
        if schema.is_a?(Hash) && schema['type'] && schema['type'] != 'string'
          begin
            val = JSON.parse(val)
          rescue JSON::ParserError
            # Some schemas allow either strings or other JSON values.
          end
        end
        args[key] = val
        rest = param.post_match
      end
      {id: "call_#{SecureRandom.hex(10)}", type: 'function', function: {name: name, arguments: JSON.generate(args)}}
    end

    # Python's json.dumps with its default separators, as the template's
    # tojson prints values.
    def self.dumps(value)
      case value
      when Hash then '{' + value.map { |k, v| "#{JSON.generate(k.to_s)}: #{dumps(v)}" }.join(', ') + '}'
      when Array then '[' + value.map { |v| dumps(v) }.join(', ') + ']'
      when Float then value.to_s.sub('.0e', 'e')
      else JSON.generate(value)
      end
    end

    private

    def checked(text)
      raise ArgumentError, 'expected text message content' unless text.is_a?(String)
      text
    end

    def escape(text) = text.gsub('<|', '< |').gsub('<image>', '< image>').gsub('<video>', '< video>')
    def header(text) = escape(text).tr("\r\n", '  ')
    def attribute(text) = header(text).gsub('&', '&amp;').gsub('"', '&quot;').gsub("'", '&#39;').gsub('<', '&lt;').gsub('>', '&gt;')
    def unescape(text) = text.gsub('&lt;', '<').gsub('&gt;', '>').gsub('&#39;', "'").gsub('&quot;', '"').gsub('&amp;', '&')

    # Text marked for Chat.tokens, so that its tokens are never read as the
    # template's delimiters.
    def mark(text)
      text = text.dup.force_encoding(Encoding::UTF_8)
      text = text.scrub unless text.valid_encoding?
      text.empty? ? text.b : Chat::OPEN + text.b + Chat::CLOSE
    end

    def unmarked(text) = text.b.delete(Chat::OPEN).delete(Chat::CLOSE).force_encoding(Encoding::UTF_8)

    # The first system message names reasoning effort as the model does.
    STRENGTH = {'Reasoning effort' => 'Reasoning strength', 'Reasoning Effort' => 'Reasoning Strength',
                'reasoning effort' => 'reasoning strength', 'REASONING EFFORT' => 'REASONING STRENGTH'}.freeze

    # The template's render_content: a string, or text parts.
    def content(value, strength: false)
      return +'' if value.nil?
      if strength
        text = content(value)
        return text if text.empty?
        renamed = STRENGTH.reduce(unmarked(text)) { |t, (from, to)| t.gsub(from, to) }
        return mark(renamed)
      end
      return mark(escape(value)) if value.is_a?(String)
      raise ArgumentError, 'expected text message content' unless value.is_a?(Array)
      value.map do |part|
        raise ArgumentError, 'expected a content part' unless part.is_a?(Hash)
        case part['type']
        when 'text', 'input_text', 'output_text' then mark(escape(checked(part.fetch('text', ''))))
        when 'image', 'input_image', 'image_url'
          @images << Chat.image_bytes(part['image_url'] || part['image'])
          IMAGE.b
        when 'video', 'input_video', 'video_url' then raise ArgumentError, 'video input is unsupported'
        else +''
        end
      end.join
    end

    def tool_name(id)
      return if id.nil?
      name = nil
      @messages.each do |m|
        next unless m['tool_calls'].is_a?(Array)
        m['tool_calls'].each { |tc| name = tc.dig('function', 'name') if tc.is_a?(Hash) && tc['id'] == id }
      end
      name
    end

    def call_parts(call)
      f = call['function'] if call.is_a?(Hash)
      raise ArgumentError, 'invalid assistant tool call' unless f.is_a?(Hash) && f['name'].is_a?(String) && !f['name'].empty?
      args = f['arguments']
      args = JSON.parse(args) if args.is_a?(String)
      raise ArgumentError, 'function arguments must be a JSON object' unless args.is_a?(Hash)
      [f['name'], args]
    rescue JSON::ParserError
      raise ArgumentError, 'function arguments must be a JSON object'
    end

    def render_call(name, args)
      text = +"<atem:function_calls>\n<atem:invoke name=\"#{mark(attribute(name))}\">\n"
      args.each do |key, value|
        rendered = case value
                   when true then 'true'
                   when false then 'false'
                   when nil then 'null'
                   when Hash, Array then mark(escape(MuseChat.dumps(value)))
                   else mark(escape(value.to_s))
                   end
        text << "<atem:parameter name=\"#{mark(attribute(key.to_s))}\">#{rendered}</atem:parameter>\n"
      end
      text << '</atem:invoke>' << "\n" << '</atem:function_calls>'
    end

    # The template's fn_line for a function tool.
    def function_line(f)
      desc = f['description'].is_a?(String) ? f['description'] : ''
      if f['defer_loading']
        desc = "#{desc} [deferred: use tool_search to load full schema]"
        return "\n{\"name\": #{mark(escape(JSON.generate(f['name'])))}, \"description\": #{mark(escape(JSON.generate(desc)))}, \"defer_loading\": true}"
      end
      p = f['parameters'] || {}
      schema = if p.empty? then '{"type": "object", "properties": {}, "additionalProperties": false}'
               elsif !p.key?('additionalProperties') then MuseChat.dumps(p)[0...-1] + ', "additionalProperties": false}'
               else MuseChat.dumps(p)
               end
      "\n{\"name\": #{mark(escape(JSON.generate(f['name'])))}, \"description\": #{mark(escape(JSON.generate(desc)))}, \"parameters\": #{mark(escape(schema))}}"
    end

    def tool_definitions
      text = +"In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      text << "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      text << "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      text << "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
      text << "Here are the functions available in JSONSchema format:\n"
      text << "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas"
      @tools.each { |tool| text << function_line(tool['function']) }
      text << "\n\n"
      text << "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
      text << "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
      text << "to=example_tool_name_1.example_function_name_1\n\n"
      text << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      text << "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      text << "</atem:invoke>\n</atem:function_calls>\n\n"
      text << "to=example_tool_name_2.example_function_name_2\n\n"
      text << "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      text << "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
      text << "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      text << "</atem:invoke>\n</atem:function_calls>\n\n"
      text << "Tool Use Constraints:\n"
      text << 'You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.'
    end

    def recipients
      names = ['"self"', '"commentary"']
      text = +"Use the appropriate recipient for each message:\n\n"
      text << "- \"self\": private reasoning and tool planning.\n"
      text << "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
      unless @tools.empty?
        first = @tools.first['function']['name']
        names << "\"#{mark(header("[func_name] (e.g., #{first})"))}\""
        text << "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
      end
      names << '"user"'
      text << "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
      text << "\n# Valid recipients: #{names.join(', ')}."
    end
  end
end
